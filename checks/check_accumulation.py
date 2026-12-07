"""Gradient accumulation over slice chunks gives the full-batch gradient.

Part A  the objective alone, on random float64 tensors: the data term and the three TVs, value and
        gradient, chunked against full. Exact to round-off. Also the control: a 3-D TV chunked
        WITHOUT the halo is not the full-batch TV, which is what the halo is for.
Part B  end to end through Reconstructor on the phantom, with the tiny-cuda-nn hash grid, in
        float32, term by term. Two full-batch gradients of the same weights already differ (the
        hash grid's backward sums with atomics in no fixed order, ~2e-8); chunking also sums the
        means in another order, so chunked vs full is float32 round-off, ~2e-7 (float32 epsilon
        is 1.2e-7). The criterion is 1e-6: a few epsilons. Without the halo, the 3-D TV's
        gradient is off by ~40 % on Part A's random tensors and by 1-6 % on the phantom
        (notebook 3).
Part C  the auto-chunk arithmetic: fit, balancing, the halo slice, the under-budget error.

    python -m checks.check_accumulation            # A, B, C (B needs the phantom and a GPU)
    python -m checks.check_accumulation --part A
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inr_demo.objective import kspace_mse, tv2d, tv3d, tv3d_neumann   # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def chunks_of(B, c):
    return [(0, B)] if c is None or c >= B else [(i, min(i + c, B)) for i in range(0, B, c)]


def rel(a, b):
    up = lambda t: t.to(torch.complex128) if t.is_complex() else t.double()   # noqa: E731
    a, b = up(torch.as_tensor(a)), up(torch.as_tensor(b))
    return float(torch.linalg.vector_norm(a - b) / max(float(torch.linalg.vector_norm(a)), 1e-300))


def _accumulate(theta, f, B, c, halo):
    """sum_c (C_c / B) * f(chunk) with backward per chunk, as Reconstructor.accumulate does."""
    theta.grad = None
    total = 0.0
    chunks = chunks_of(B, c)
    for c0, c1 in chunks:
        w = 1.0 if len(chunks) == 1 else (c1 - c0) / B
        h0 = c0 - 1 if (halo and c0 > 0) else c0
        v = f(theta[h0:c1], None if len(chunks) == 1 else (c0, c1, B))
        (w * v).backward()
        total += w * float(v)
    return total, theta.grad.clone()


def part_a():
    print('=' * 72 + '\nPart A - the objective alone, float64\n' + '=' * 72)
    torch.manual_seed(0)
    B, T, nc, vy, vz = 11, 3, 4, 12, 10
    img = torch.randn(B, T, vy, vz, dtype=torch.complex128, device=DEV)
    csm = torch.randn(B, nc, vy, vz, dtype=torch.complex128, device=DEV)
    mask = torch.rand(T, nc, vy, vz, device=DEV) < 0.3
    obs = mask.flatten().nonzero().squeeze(1)
    kdata = torch.randn(B, obs.numel(), dtype=torch.complex128, device=DEV)
    frac = obs.numel() / mask.numel()

    def data_term(x, ch):
        c0, c1 = (0, B) if ch is None else ch[:2]
        return kspace_mse(x, kdata[c0:c1], csm[c0:c1], obs, frac)

    cases = {'data term': (data_term, False), 'tv2d': (tv2d, False), 'tv3d': (tv3d, True),
             'tv3d_neumann': (tv3d_neumann, True)}
    worst = 0.0
    for name, (f, halo) in cases.items():
        for c in (1, 2, 3, 4, 5, 10):
            if halo and c < 2:
                continue
            theta = img.clone().requires_grad_(True)
            v_full, g_full = _accumulate(theta, f, B, None, halo)
            v_chunk, g_chunk = _accumulate(theta, f, B, c, halo)
            e = max(abs(v_full - v_chunk) / abs(v_full), rel(g_full, g_chunk))
            worst = max(worst, e)
            print(f"  {name:13s} chunk {c:2d}: value {v_full:.12e} vs {v_chunk:.12e}   "
                  f"rel. error (value, gradient) {e:.1e}")
    assert worst < 1e-12, f"chunked objective differs from full batch: {worst:.1e}"

    # control: tv3d per chunk WITHOUT the halo (each chunk's own pair-mean, seams dropped)
    theta = img.clone().requires_grad_(True)
    v_full, g_full = _accumulate(theta, lambda x, ch: tv3d(x, None), B, None, False)
    v_naive, g_naive = _accumulate(theta, lambda x, ch: tv3d(x, None), B, 4, False)
    e = rel(g_full, g_naive)
    print(f"  control: tv3d chunk 4 without the halo: value {v_naive:.6e} vs {v_full:.6e}, "
          f"gradient rel. error {e:.1e}")
    assert e > 1e-3, "the control did not exercise the chunk seams"
    print('Part A: PASS\n')


def part_b(slab=(40, 64), chunks=(16, 8, 5, 2), weight=3e-4, warm=30):
    from inr_demo import load_volume
    from inr_demo.recon import Reconstructor, seed_everything
    print('=' * 72 + f'\nPart B - end to end with the hash grid, slices {slab}, TV {weight:g}\n' + '=' * 72)
    vol = load_volume(verbose=False)
    for method in ('blockwise', 'fully3d'):
        seed_everything(35)
        x0, x1 = slab if method == 'fully3d' else (slab[0], slab[0] + 16)
        rec = Reconstructor(vol, x0, x1, method, weight, chunk=None)
        for _ in range(warm):                 # off the initialization: TV gradients are ~0 there
            rec.step()
        for terms in (('dc',), ('reg',)):
            rec.chunk = None
            _, _, g1 = rec.gradient(terms)
            _, _, g2 = rec.gradient(terms)
            floor = rel(g1, g2)
            for c in chunks:
                if c >= rec.B:
                    continue
                rec.chunk = c
                _, _, gc = rec.gradient(terms)
                err = rel(g1, gc)
                limit = max(3 * floor, 1e-6)              # a few float32 epsilons
                ok = err <= limit
                print(f"  {method:9s} {terms[0]:3s} chunk {c:2d}: chunked vs full {err:.1e}   "
                      f"full vs full {floor:.1e}   {'ok' if ok else 'FAIL'}")
                assert ok, f"{method} {terms[0]} chunk {c}: {err:.1e} > {limit:.1e}"
        del rec
        torch.cuda.empty_cache()
    print('Part B: PASS\n')


def part_c():
    from inr_demo.recon import chunk_for_budget
    print('=' * 72 + '\nPart C - the auto-chunk arithmetic\n' + '=' * 72)
    assert chunk_for_budget(160, 100, 10, 0.1) is None                        # full batch fits
    assert chunk_for_budget(160, 11.75, 10, 0.1) == 16                        # 17 -> 10 x 16
    assert chunk_for_budget(160, 11.85, 10, 0.1, halo=True) == 16             # 18 - halo -> 10 x 16
    assert chunk_for_budget(160, 10.35, 10, 0.1, halo=True) == 2              # 2 + halo = 3 slices
    assert chunk_for_budget(100, 15.05, 10, 0.1) == 50                        # 50 -> 2 x 50
    assert chunk_for_budget(100, 14.95, 10, 0.1) == 34                        # 49 -> 3 x 34
    for b in (10.35, 11, 12, 15, 20, 30):
        c = chunk_for_budget(160, b, 10, 0.1, halo=True)
        assert c is None or 10 + 0.1 * (c + 1) <= b + 1e-9, (b, c)
    try:
        chunk_for_budget(160, 10.15, 10, 0.1, halo=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError('under budget: expected an error')
    print('  fit, balancing, the halo slice and the under-budget error: ok\nPart C: PASS\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', default='all', choices=['A', 'B', 'C', 'all'])
    a = ap.parse_args()
    if a.part in ('A', 'all'):
        part_a()
    if a.part in ('C', 'all'):
        part_c()
    if a.part in ('B', 'all'):
        part_b()
