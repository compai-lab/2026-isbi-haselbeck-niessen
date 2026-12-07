"""Scoring reconstructions against the noise-free reference, inside the brain.

Snapshots   the in-brain magnitudes of the whole volume every few epochs (14 MB each, float16),
            plus the three orthogonal planes through the brain's centre for display.
Scorer      in-brain SSIM and PSNR of every x-slice and TI of a snapshot:
              1. reconstruction and reference keep their brain voxels only (zero elsewhere);
              2. the reconstruction is put on the reference's scale by one gain, the ratio of the
                 two images' [1 %, 99 %] percentile ranges;
              3. both are clipped to the reference's [1 %, 99 %] band and mapped onto [0, 1];
              4. SSIM (7 x 7 uniform window, scikit-image's definition) and squared error of each
                 (x-slice, TI) plane, averaged over that plane's brain voxels.
            The volume's value is the brain-voxel-weighted mean over x-slices of the TI mean.
near_peak   every x-slice's SSIM curve against its own best: when is each slice near its peak,
            and is it near it at the ONE epoch the whole volume has to stop at?
tv_excess   mean |difference| of neighbouring voxels along x (through-plane), Vy and Vz
            (in-plane), over voxel pairs with both voxels in the brain, TIs pooled: the
            reconstruction's (times the same gain) over the reference's, minus 1, in %.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F

LOW, HIGH = 0.01, 0.99
SSIM_WIN, K1, K2 = 7, 0.01, 0.03
MIN_PLANE_FRAC = 0.01           # score an x-slice holding at least 1 % brain voxels
MIN_SLICE_VOX = 1000            # near-peak: slices with fewer brain voxels have noisy curves
TV_AXES = ('x', 'y', 'z')


def centre_planes(brain) -> dict:
    c = np.round(np.argwhere(brain).mean(0)).astype(int)
    return {'x': int(c[0]), 'y': int(c[1]), 'z': int(c[2])}


def epoch_grid(epochs: int, interval: int) -> list:
    return sorted(set(range(0, epochs, interval)) | {epochs - 1})


class Snapshots:
    """Records reconstruct()'s images: in-brain magnitudes (E, TI, N_brain) float16 into `path`
    (a .npy memmap, ~1.4 GB for 101 snapshots) and the centre planes in RAM."""

    def __init__(self, vol, epochs: list, path, device='cuda'):
        X, n_ti, _, vy, vz = vol.shape
        counts = vol.brain.reshape(X, -1).sum(1)
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(int)
        self.brain = torch.from_numpy(vol.brain).to(device)
        self.epochs = list(epochs)
        self.index = {e: i for i, e in enumerate(self.epochs)}
        self.data = np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float16,
                                              shape=(len(self.epochs), n_ti, int(self.offsets[-1])))
        self.centre = centre_planes(vol.brain)
        E = len(self.epochs)
        self.planes = {'x': np.zeros((E, n_ti, vy, vz), np.float16),
                       'y': np.zeros((E, n_ti, X, vz), np.float16),
                       'z': np.zeros((E, n_ti, X, vy), np.float16)}

    def wants(self, epoch) -> bool:
        return epoch in self.index

    def __call__(self, epoch, x, img):
        """img (n, TI, Vy, Vz) complex: slices x .. x+n at `epoch`."""
        i, n = self.index[epoch], img.shape[0]
        mag = img.abs().half()
        vals = mag.permute(1, 0, 2, 3)[:, self.brain[x:x + n]]            # (TI, brain voxels)
        self.data[i, :, self.offsets[x]:self.offsets[x + n]] = vals.cpu().numpy()
        c = self.centre
        if x <= c['x'] < x + n:
            self.planes['x'][i] = mag[c['x'] - x].cpu().numpy()
        self.planes['y'][i][:, x:x + n] = mag[:, :, c['y'], :].permute(1, 0, 2).cpu().numpy()
        self.planes['z'][i][:, x:x + n] = mag[:, :, :, c['z']].permute(1, 0, 2).cpu().numpy()


def _quantiles(v):
    """(p1, p99) of the positive entries, or None."""
    v = v[v > 0]
    if v.numel() == 0:
        return None
    q = torch.quantile(v, torch.tensor([LOW, HIGH], device=v.device, dtype=v.dtype))
    return (q[0], q[1]) if float(q[1] - q[0]) >= 1e-8 else None


def _box(x):
    """scipy.ndimage.uniform_filter(size=7, mode='reflect') over the last two axes of (N, H, W)."""
    p = SSIM_WIN // 2
    for dim in (-2, -1):
        n = x.shape[dim]
        idx = torch.arange(-p, n + p, device=x.device)
        idx = torch.where(idx < 0, -idx - 1, idx)
        idx = torch.where(idx >= n, 2 * n - idx - 1, idx)
        x = x.index_select(dim, idx)
    # accumulated in float64 and rounded to float32, as scipy does (a convolution could run in TF32)
    return F.avg_pool2d(x.double().unsqueeze(1), SSIM_WIN, stride=1).squeeze(1).float()


def ssim_maps(a, b):
    """Per-pixel SSIM of (N, H, W) image pairs on [0, 1]: scikit-image's structural_similarity
    (data_range 1, 7 x 7 uniform window, sample covariance), full map."""
    cov = SSIM_WIN ** 2 / (SSIM_WIN ** 2 - 1)
    ux, uy = _box(a), _box(b)
    uxx, uyy, uxy = _box(a * a), _box(b * b), _box(a * b)
    vx, vy, vxy = cov * (uxx - ux * ux), cov * (uyy - uy * uy), cov * (uxy - ux * uy)
    c1, c2 = K1 ** 2, K2 ** 2
    return ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))


class Scorer:
    """Everything about the reference that every score needs, computed once per volume."""

    def __init__(self, vol, device='cuda'):
        self.dev = torch.device(device)
        X, self.n_ti, _, vy, vz = vol.shape
        self.shape = (X, self.n_ti, vy, vz)
        self.brain = vol.brain
        self.brain_t = torch.from_numpy(vol.brain).to(self.dev)
        self.nvox = vol.brain.reshape(X, -1).sum(1)
        self.planes = np.flatnonzero(self.nvox >= MIN_PLANE_FRAC * vy * vz)
        self.centre = centre_planes(vol.brain)
        # The reference as the runs see it: float16 magnitude.
        self.ref = np.abs(vol.reference).astype(np.float16).astype(np.float32)   # (X, TI, Vy, Vz)
        self.ref_brain = self.to_brain(torch.from_numpy(self.ref).to(self.dev))
        self.lo, self.hi = _quantiles(self.ref_brain)
        self.ref_tv = {ax: self._tv_profile(torch.from_numpy(self.ref).to(self.dev), ax) for ax in TV_AXES}
        pair = self._pairs()
        inb = self.nvox > 0
        self.tv_pos = {'x': inb[:-1] & inb[1:], 'y': inb, 'z': inb}
        self.tv_keep = {ax: self.tv_pos[ax] & (pair[ax].sum((1, 2)) >= MIN_SLICE_VOX) for ax in TV_AXES}

    def to_brain(self, vol):
        """(X, TI, Vy, Vz) -> (TI, N_brain)"""
        return vol.permute(1, 0, 2, 3)[:, self.brain_t]

    def to_volume(self, brain_vals) -> torch.Tensor:
        """(TI, N_brain) -> (X, TI, Vy, Vz), zero outside the brain."""
        X, n_ti, vy, vz = self.shape
        out = torch.zeros((n_ti, X, vy, vz), dtype=torch.float32, device=self.dev)
        out[:, self.brain_t] = torch.as_tensor(brain_vals, device=self.dev).float()
        return out.permute(1, 0, 2, 3)

    def gain(self, a):
        """The scalar that puts in-brain magnitudes `a` (TI, N) on the reference's scale."""
        q = _quantiles(a)
        if q is None:
            return 1.0
        return float((self.hi - self.lo) / (q[1] - q[0]))

    @torch.no_grad()
    def score(self, a) -> dict:
        """In-brain SSIM and PSNR (X, TI) of one snapshot (TI, N_brain); nan off the scored planes."""
        a = torch.as_tensor(a, device=self.dev).float()
        g = self.gain(a)
        norm = lambda v: (v.clamp(self.lo, self.hi) - self.lo) / (self.hi - self.lo)
        A, B = self.to_volume(norm(a * g)), self.to_volume(norm(self.ref_brain))
        X, n_ti = self.shape[:2]
        ssim = np.full((X, n_ti), np.nan)
        psnr = np.full((X, n_ti), np.nan)
        for s0 in range(0, len(self.planes), 32):
            p = torch.as_tensor(self.planes[s0:s0 + 32], device=self.dev)
            a_, b_ = A[p].flatten(0, 1), B[p].flatten(0, 1)                    # (n * TI, Vy, Vz)
            m = self.brain_t[p].repeat_interleave(n_ti, 0).float()
            cnt = m.sum((1, 2))
            s = (ssim_maps(a_, b_) * m).sum((1, 2)) / cnt
            mse = ((a_ - b_) ** 2 * m).sum((1, 2)) / cnt
            idx = self.planes[s0:s0 + 32]
            ssim[idx] = s.reshape(-1, n_ti).cpu().numpy()
            psnr[idx] = (10 * torch.log10(1 / mse)).reshape(-1, n_ti).cpu().numpy()
        return {'ssim': ssim, 'psnr': psnr, 'gain': g}

    def volume_value(self, per_plane):
        """(X, TI) -> the brain-voxel-weighted mean over x-slices of the TI mean."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            v = np.nanmean(per_plane, axis=1)
        ok = np.isfinite(v)
        return float((v[ok] * self.nvox[ok]).sum() / self.nvox[ok].sum())

    # ---------------------------------------------------------------- TV
    def _pairs(self):
        m = self.brain
        return {'x': m[1:] & m[:-1], 'y': m[:, 1:] & m[:, :-1], 'z': m[:, :, 1:] & m[:, :, :-1]}

    def _tv_profile(self, v, axis):
        """Mean |difference| along `axis` per x position over in-brain voxel pairs, TIs pooled.
        'x': one value per slice boundary (X-1,), 'y' / 'z': one per slice (X,)."""
        m = self.brain_t
        if axis == 'x':
            d, pair = (v[1:] - v[:-1]).abs(), (m[1:] & m[:-1])[:, None]
        elif axis == 'y':
            d, pair = (v[:, :, 1:] - v[:, :, :-1]).abs(), (m[:, 1:] & m[:, :-1])[:, None]
        else:
            d, pair = (v[:, :, :, 1:] - v[:, :, :, :-1]).abs(), (m[:, :, 1:] & m[:, :, :-1])[:, None]
        pair = pair.expand_as(d)
        den = pair.sum((1, 2, 3)).double()
        num = torch.where(pair, d, 0).sum((1, 2, 3)).double()
        out = (num / den).cpu().numpy()
        out[den.cpu().numpy() == 0] = np.nan
        return out

    @torch.no_grad()
    def tv_excess(self, a) -> dict:
        """{'gain', 'whole': {x, y, z, in}, 'profile': {x, y, z, in}} in % for in-brain
        magnitudes `a` (TI, N). 'in' is the mean of Vy and Vz. The whole-volume value averages
        each profile over its in-brain positions before the ratio."""
        a = torch.as_tensor(a, device=self.dev).float()
        g = self.gain(a)
        vol = self.to_volume(a)
        whole, prof = {}, {}
        for ax in TV_AXES:
            p, r = self._tv_profile(vol, ax), self.ref_tv[ax]
            ok = self.tv_pos[ax] & np.isfinite(p) & np.isfinite(r)
            whole[ax] = float(100 * (g * p[ok].mean() / r[ok].mean() - 1))
            with np.errstate(invalid='ignore', divide='ignore'):
                prof[ax] = np.where(self.tv_keep[ax], 100 * (g * p / r - 1), np.nan)
        whole['in'] = 0.5 * (whole['y'] + whole['z'])
        prof['in'] = 0.5 * (prof['y'] + prof['z'])
        return {'gain': g, 'whole': whole, 'profile': prof}


# -------------------------------------------------------------------- near-peak per slice

def _window(ep, y, tol):
    """The contiguous run of epochs around argmin(y) with y < tol, edges interpolated:
    (lo, hi, open). `open`: the run reaches the last snapshot, so hi is a lower bound."""
    i = int(np.argmin(y))
    if not y[i] < tol:
        return np.nan, np.nan, False
    j = i
    while j > 0 and y[j - 1] < tol:
        j -= 1
    lo = ep[j] if j == 0 else ep[j] - (tol - y[j]) / (y[j - 1] - y[j]) * (ep[j] - ep[j - 1])
    k = i
    while k < len(y) - 1 and y[k + 1] < tol:
        k += 1
    is_open = k == len(y) - 1
    hi = ep[k] if is_open else ep[k] + (tol - y[k]) / (y[k + 1] - y[k]) * (ep[k + 1] - ep[k])
    return float(lo), float(hi), bool(is_open)


def near_peak(epochs, ssim, nvox, vol_ssim, tol=0.005, q=95) -> dict:
    """Every x-slice (>= MIN_SLICE_VOX brain voxels) against its OWN best in-brain SSIM.

    epochs (E,), ssim (E, X, TI), nvox (X,), vol_ssim (E,) the whole-volume curve.
      planes (n,)        the x-slices kept
      rel (E, n)         SSIM over the slice's own maximum
      lo, hi, open (n,)  its window: epochs with rel >= 1 - tol
      best (n,)          its best epoch
      t_star, peak       the whole-volume SSIM peak and its epoch: where a volume without a
                         reference would stop
      near (n,), regret  rel >= 1 - tol at t_star; 1 - rel there
      W, W_open          p95 stop window: epochs at which 95 % of the slices are near-peak
    """
    ep = np.asarray(epochs, dtype=float)
    with warnings.catch_warnings():                                  # unscored slices: all nan
        warnings.simplefilter('ignore', RuntimeWarning)
        S = np.nanmean(ssim, axis=2)                                 # (E, X)
    planes = np.flatnonzero((nvox >= MIN_SLICE_VOX) & np.isfinite(S).all(0))
    S = S[:, planes]
    best = S.max(0)
    rel = S / best
    win = [_window(ep, 1 - rel[:, j], tol) for j in range(S.shape[1])]
    i = int(np.nanargmax(vol_ssim))
    regret = 1 - rel[i]
    lo, hi, op = _window(ep, np.percentile(1 - rel, q, axis=1), tol)
    return dict(epochs=np.asarray(epochs), planes=planes, S=S, rel=rel,
                lo=np.array([w[0] for w in win]), hi=np.array([w[1] for w in win]),
                open=np.array([w[2] for w in win]), best=np.asarray(epochs)[S.argmax(0)],
                t_star=int(epochs[i]), peak=float(vol_ssim[i]), near=regret <= tol, regret=regret,
                W=0.0 if np.isnan(lo) else hi - lo, W_open=op)


def seam_bump(profile_x, period=16):
    """Mean excess of the block-seam boundaries (slice 16k-1 | 16k) over their two neighbours,
    in percentage points: a block-wise fit that disagrees with itself across blocks shows here."""
    r = np.asarray(profile_x, dtype=float)
    i = np.arange(1, len(r) - 1)
    bump = r[1:-1] - 0.5 * (r[:-2] + r[2:])
    s = bump[(i % period == period - 1) & np.isfinite(bump)]
    return float(s.mean()) if s.size else float('nan')
