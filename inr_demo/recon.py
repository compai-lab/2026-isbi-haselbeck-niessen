"""Fitting networks to the volume: slice-wise, block-wise or fully 3D, with exact gradient
accumulation over slice chunks.

    Reconstructor(vol, x0, x1, 'fully3d', reg_weight=3e-4, chunk='auto')   one network, slices [x0, x1)
    reconstruct(vol, 'slicewise', epochs=1000, reg_weight=3e-4, recorder=...)   the whole volume

The three methods differ only in how many x-slices one network covers. Their network sizes are
those of the study this demo comes from: the hash table grows with the voxels one network covers
(2^14 / 2^20 / 2^22 entries per level), the MLP with it (64 / 128 / 256 wide). Each takes the
TV of its own dimension.

`chunk` (number of slices per forward/backward) changes MEMORY, never the optimization: every
epoch is ONE Adam step on the exact full-batch gradient (see objective.py for why). `'auto'`
measures the memory of two small chunks and takes the largest chunk that fits the free GPU memory;
None is the full batch.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .model import INR, coordinate_grid, n_parameters
from .objective import REGULARIZERS, kspace_mse


@dataclass(frozen=True)
class Method:
    label: str
    slices_per_net: Optional[int]       # None: the whole volume
    log2_hashmap_size: int
    hidden: tuple
    tv: str                             # the TV of the method's own dimension


METHODS = {
    'slicewise': Method('Slice-wise', 1, 14, (64, 64), 'tv2d'),
    'blockwise': Method('Block-wise (16 slices)', 16, 20, (128, 128), 'tv3d_neumann'),
    'fully3d': Method('Fully 3D', None, 22, (256, 256), 'tv3d'),
}
LR = 1e-2


def blocks(n_slices: int, per_net) -> list:
    """Contiguous [x0, x1) per network."""
    if per_net is None or per_net >= n_slices:
        return [(0, n_slices)]
    return [(i, min(i + per_net, n_slices)) for i in range(0, n_slices, per_net)]


def gpu_budget_bytes(fraction=0.85, reserve_gb=0.5, device=None) -> int:
    """Ceiling on the TOTAL bytes this process may hold: what it holds already, plus free memory,
    plus torch's cached blocks, times `fraction`, minus a reserve."""
    free, _ = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    cached = torch.cuda.memory_reserved(device) - allocated
    return int((allocated + free + cached) * fraction - reserve_gb * 1e9)


class Reconstructor:
    """One network fitted to the x-slices [x0, x1) of `vol`.

    The epoch is evaluated in contiguous chunks of `chunk` slices whose gradients accumulate into
    the same .grad buffers before the single optimizer step.
    """

    def __init__(self, vol, x0: int, x1: int, method: str, reg_weight: float = 0.0,
                 chunk='auto', lr: float = LR, tv: str = None, device=None):
        self.dev = torch.device(device or 'cuda')
        self.method = METHODS[method]
        self.x0, self.x1 = int(x0), int(x1)
        B = self.B = self.x1 - self.x0
        X, self.n_ti, nc, self.vy, self.vz = vol.shape
        self.kdata = vol.kdata[x0:x1].to(self.dev)                      # (B, N_obs)
        self.csm = vol.csm[x0:x1].to(self.dev)                          # (B, coil, Vy, Vz)
        self.obs = vol.obs.to(self.dev)
        self.obs_fraction = vol.obs.numel() / (self.n_ti * nc * self.vy * self.vz)
        self.grid = coordinate_grid(B, self.vy, self.vz, self.dev)
        self.net = INR(self.grid.shape[-1], self.n_ti, self.method.log2_hashmap_size,
                       self.method.hidden, finest=max(B, self.vy, self.vz)).to(self.dev)
        self.optimizer = torch.optim.Adam([{'params': self.net.parameters(), 'lr': lr,
                                            'fused': True, 'weight_decay': 0.0}])
        self.reg_weight = float(reg_weight or 0.0)
        self.reg_name = tv or self.method.tv
        self.reg, self.halo = REGULARIZERS[self.reg_name] if self.reg_weight else (None, False)
        self.chunk_info = {'source': 'given'}
        self.chunk = self._auto_chunk() if chunk == 'auto' else chunk

    # ------------------------------------------------------------------ chunks
    @property
    def chunks(self) -> list:
        c = self.chunk
        if c is None or c >= self.B:
            return [(0, self.B)]
        if self.halo and c < 2:
            raise ValueError("a 3-D TV needs chunks of at least 2 slices (chunk 0 has no halo)")
        return [(i, min(i + c, self.B)) for i in range(0, self.B, c)]

    def image(self, s0=0, s1=None) -> torch.Tensor:
        """(n, TI, Vy, Vz) complex: the network's image of its slices s0..s1 (relative)."""
        return self.net(self.grid[s0:self.B if s1 is None else s1]).permute(0, 3, 1, 2)

    def chunk_loss(self, c0, c1, halo):
        """Data term, weighted regularizer and image of the slices [c0, c1), on the graph."""
        h0 = c0 - 1 if (halo and c0 > 0) else c0
        img_ext = self.image(h0, c1)
        img = img_ext[c0 - h0:]
        dc = kspace_mse(img, self.kdata[c0:c1], self.csm[c0:c1], self.obs, self.obs_fraction)
        if self.reg is None:
            return dc, None, img
        chunk = None if (c0 == 0 and c1 == self.B) else (c0, c1, self.B)
        reg = self.reg_weight * self.reg(img_ext if self.halo else img, chunk)
        return dc, reg, img

    def accumulate(self, on_chunk=None, terms=('dc', 'reg')):
        """zero_grad, then forward + backward chunk by chunk: .grad holds the full-batch gradient.
        Returns (data term, weighted regularizer) of the full batch. `on_chunk(c0, img)` sees each
        chunk's image (detached, before any step). `terms` picks what is backpropagated."""
        self.optimizer.zero_grad(set_to_none=True)
        chunks = self.chunks
        single = len(chunks) == 1
        halo = self.halo and not single
        dc_sum = torch.zeros((), device=self.dev)
        reg_sum = torch.zeros((), device=self.dev)
        for c0, c1 in chunks:
            w = 1.0 if single else (c1 - c0) / self.B
            dc, reg, img = self.chunk_loss(c0, c1, halo)
            if 'reg' in terms and reg is not None:
                loss = dc + reg if 'dc' in terms else reg
            else:
                loss = dc
            (loss if single else w * loss).backward()
            dc_sum += dc.detach() * w
            if reg is not None:
                reg_sum += reg.detach() * w
            if on_chunk is not None:
                on_chunk(c0, img.detach())
            del dc, reg, img, loss
        return dc_sum, reg_sum

    def step(self, on_chunk=None):
        """One epoch: the accumulated gradient, then ONE optimizer step. Out of GPU memory, the
        chunk is halved and the epoch run again: exact, since nothing has stepped yet."""
        while True:
            try:
                dc, reg = self.accumulate(on_chunk)
                break
            except torch.cuda.OutOfMemoryError:
                current = self.chunks[0][1]
                floor = 2 if self.halo else 1
                if current <= floor:
                    raise
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                self.chunk = max(current // 2, floor)
                print(f"[chunk] out of memory at chunk {current}; running the epoch again at {self.chunk}")
        self.optimizer.step()
        return float(dc), float(reg)

    def gradient(self, terms=('dc', 'reg')):
        """(data term, regularizer, flat gradient of `terms`) at the current weights, no step."""
        dc, reg = self.accumulate(terms=terms)
        g = torch.cat([p.grad.reshape(-1) for p in self.net.parameters()])
        self.optimizer.zero_grad(set_to_none=True)
        return float(dc), float(reg), g

    # ------------------------------------------------------------------ auto chunk
    def _probe(self, c) -> int:
        """Peak bytes allocated by one forward/backward over chunk 0 of `c` slices."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        dc, reg, img = self.chunk_loss(0, c, halo=False)
        (dc if reg is None else dc + reg).backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del dc, reg, img
        self.optimizer.zero_grad(set_to_none=True)
        return peak

    def _auto_chunk(self, probe=(2, 8), fraction=0.85, reserve_gb=0.5):
        """The largest chunk whose memory fits, from mem(C) = resident + per_slice * C fitted
        through two probes. Chunks are balanced (160 -> 10 x 16, not 9 x 17 + 7)."""
        floor = 2 if self.halo else 1
        if self.B <= floor + 1 or self.dev.type != 'cuda':
            return None
        sizes = sorted({min(max(c, floor), self.B) for c in probe})
        (c1, m1), (c2, m2) = [(c, self._probe(c)) for c in sizes]
        per_slice = max((m2 - m1) / (c2 - c1), 1.0)
        resident = m1 - per_slice * c1
        # Adam's two moments appear at the first step, after the probes.
        adam = 2 * sum(p.numel() * p.element_size() for p in self.net.parameters())
        budget = gpu_budget_bytes(fraction, reserve_gb)
        self.chunk_info = {'source': 'auto', 'resident_gb': resident / 1e9, 'adam_gb': adam / 1e9,
                           'per_slice_gb': per_slice / 1e9, 'budget_gb': budget / 1e9}
        torch.cuda.reset_peak_memory_stats()
        return chunk_for_budget(self.B, budget / 1e9, resident / 1e9 + adam / 1e9,
                                per_slice / 1e9, self.halo)


def chunk_for_budget(n_slices, budget_gb, fixed_gb, per_slice_gb, halo=False):
    """The auto chunk: the most slices C with fixed + per_slice * (C + halo) <= budget, balanced
    over the chunks (160 at most 17 -> 10 x 16, not 9 x 17 + 7); None if the full batch fits."""
    floor = 2 if halo else 1
    c_max = int((budget_gb - fixed_gb) // per_slice_gb) - (1 if halo else 0)
    if c_max < floor:
        raise RuntimeError(f"not enough GPU memory for even {floor} slice(s) per chunk "
                           f"({fixed_gb:.1f} GB fixed + {per_slice_gb:.2f} GB/slice, "
                           f"budget {budget_gb:.1f} GB)")
    if c_max >= n_slices:
        return None
    return math.ceil(n_slices / math.ceil(n_slices / c_max))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reconstruct(vol, method: str, epochs: int = 1000, reg_weight: float = 0.0, seed: int = 35,
                chunk='auto', recorder=None, wants=None, verbose=True) -> dict:
    """Fit `method`'s networks over the whole volume, one after the other.

    `recorder(epoch, x, img)` receives the images of slices x.. (detached, complex) at every epoch
    `wants(epoch)` accepts: the image an epoch's forward pass produced, i.e. before its step.
    Returns the loss history (n_networks, epochs), timing and memory.
    """
    m = METHODS[method]
    seed_everything(seed)            # once: each network's MLP draws its init from the stream
    nets = blocks(vol.n_slices, m.slices_per_net)
    dc_hist = np.zeros((len(nets), epochs), np.float64)
    reg_hist = np.zeros((len(nets), epochs), np.float64)
    torch.cuda.reset_peak_memory_stats()
    peak, chunk_log, t0 = 0.0, [], time.perf_counter()
    train_s = 0.0
    for b, (x0, x1) in enumerate(nets):
        rec = Reconstructor(vol, x0, x1, method, reg_weight, chunk=chunk)
        if b == 0 and verbose:
            print(f"[{method}] {len(nets)} network(s) of {x1 - x0} slice(s), "
                  f"{n_parameters(rec.net):,} parameters each; chunk "
                  f"{rec.chunk or 'none (full batch)'} ({rec.chunk_info['source']})")
        for epoch in range(epochs):
            want = recorder is not None and (wants is None or wants(epoch))
            hook = (lambda c0, img, e=epoch: recorder(e, x0 + c0, img)) if want else None
            ts = time.perf_counter()
            dc_hist[b, epoch], reg_hist[b, epoch] = rec.step(hook)
            train_s += time.perf_counter() - ts
            if verbose and len(nets) == 1 and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"[{method}] epoch {epoch:4d}  data {dc_hist[b, epoch]:.4e}  "
                      f"reg {reg_hist[b, epoch]:.3e}  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        chunk_log.append(rec.chunk)
        peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
        del rec
        if verbose and len(nets) > 1 and (b + 1) % max(1, len(nets) // 4) == 0:
            print(f"[{method}] {b + 1}/{len(nets)} networks ({time.perf_counter() - t0:.0f} s)")
    torch.cuda.empty_cache()
    return {'dc': dc_hist, 'reg': reg_hist, 'wall_s': time.perf_counter() - t0, 'peak_gb': peak,
            'chunks': chunk_log, 'n_networks': len(nets)}
