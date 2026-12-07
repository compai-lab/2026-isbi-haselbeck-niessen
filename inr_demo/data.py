"""Load the BrainWeb phantom, undersample it with a CPD mask, and put it on the training scale.

    vol = load_volume()                       # data/brainweb_1p5mm under the R = 22 mask
    vol = load_volume(mask=10)                # any data/cpd_masks/ file, by its R (or a path)

The k-space is stored (x, y, z, coil, TI) with x the fully sampled readout. A 1-D inverse FFT
along x turns it into hybrid space (x, ky, kz): every x-slice is then an independent 2-D
problem, which is what lets one network per slice, per block of slices or per volume fit the
same data, and what makes the slice-chunked gradient accumulation exact.

Only the sampled entries are kept: one row per x-slice of the entries the mask marks in its
(TI, coil, ky, kz) grid, the same set for every slice. At R = 22 that is 229 MB for the whole
volume instead of 3.8 GB.

Intensity: the k-space is multiplied by one constant so its maximum is 100 (taken before
undersampling, so it does not move with R); the reference is multiplied by its own constant so
that its in-brain 99th percentile equals that of the zero-filled adjoint of the fully sampled
data, i.e. where the reconstruction will land.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('INR_DEMO_DATA', REPO / 'data' / 'brainweb_1p5mm'))
MASK_DIR = REPO / 'data' / 'cpd_masks'
DEFAULT_R = 22.00


def fft2c(x, dim=(-2, -1)):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim), norm='ortho', dim=dim), dim=dim)


def ifft2c(x, dim=(-2, -1)):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim), norm='ortho', dim=dim), dim=dim)


def ifft1c(x, dim=0):
    return torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(x, dim=dim), norm='ortho', dim=dim), dim=dim)


def mask_path(R=DEFAULT_R) -> Path:
    """The CPD mask file for acceleration R (a number, matched to the file name) or a path."""
    if isinstance(R, (str, Path)) and Path(R).exists():
        return Path(R)
    hits = [p for p in sorted(MASK_DIR.glob('cpd_mask_160x128_*.mat'))
            if abs(float(p.name.split('R=')[1].split('_')[0]) - float(R)) < 0.01]
    if not hits:
        have = [p.name.split('R=')[1].split('_')[0] for p in sorted(MASK_DIR.glob('*.mat'))]
        raise FileNotFoundError(f"no CPD mask for R = {R} in {MASK_DIR} (have R = {', '.join(have)})")
    return hits[0]


def load_cpd_mask(path) -> np.ndarray:
    """(TI, ky, kz) bool. The complementary Poisson-disc masks were made in MATLAB with E. Levine's
    CPD code (Levine et al., MRM 2017): 10 inversion TIs at R, 2 wait TIs at a lower R, each TI
    a small fully sampled centre and its own, nearly disjoint Poisson-disc pattern elsewhere;
    this repository only reads them (data/cpd_masks/README.md)."""
    from scipy.io import loadmat
    return np.moveaxis(np.asarray(loadmat(str(path))['M']), -1, 0).astype(bool)


@dataclass
class Volume:
    """One undersampled scan, on the training scale.

    kdata      (X, N_obs) complex64, host   the sampled hybrid k-space of every x-slice
    obs        (N_obs,) int64               flat indices of those entries in (TI, coil, Vy, Vz)
    mask       (TI, Vy, Vz) bool            the sampling mask
    csm        (X, coil, Vy, Vz) complex64  coil sensitivity maps, host
    brain      (X, Vy, Vz) bool             brain mask (CSF, GM, WM)
    reference  (X, TI, Vy, Vz) complex64    noise-free ground truth on the reconstruction's scale
    """
    kdata: torch.Tensor
    obs: torch.Tensor
    mask: np.ndarray
    csm: torch.Tensor
    brain: np.ndarray
    reference: np.ndarray
    R: float
    k_scale: float
    ref_scale: float
    mask_file: str
    root: str

    @property
    def shape(self):
        """(X, TI, coil, Vy, Vz)"""
        return (self.csm.shape[0], self.mask.shape[0], self.csm.shape[1], *self.mask.shape[1:])

    @property
    def n_slices(self):
        return self.csm.shape[0]

    @property
    def n_ti(self):
        return self.mask.shape[0]

    def zero_filled(self, x) -> np.ndarray:
        """(TI, Vy, Vz) coil-combined zero-filled adjoint of x-slice `x` (for a look at the data)."""
        X, nti, nc, vy, vz = self.shape
        dense = torch.zeros(nti * nc * vy * vz, dtype=torch.complex64)
        dense[self.obs] = self.kdata[x]
        coil = ifft2c(dense.reshape(nti, nc, vy, vz))
        return (coil * self.csm[x].conj()[None]).sum(1).numpy()


def load_volume(root=DATA_DIR, mask=DEFAULT_R, device=None, verbose=True) -> Volume:
    """The phantom under `mask` (an R from data/cpd_masks/, a mask file, or None: fully sampled
    on the scan's own k-space support). Needs ~5 GB of RAM while loading."""
    root = Path(root)
    if not (root / 'meta.json').exists():
        raise FileNotFoundError(f"no phantom in {root}: run `python -m inr_demo.phantom` first")
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    # (x, y, z, coil, TI) -> hybrid space, one TI at a time on the device.
    k = torch.from_numpy(np.load(root / 'kspace.npy'))
    X, vy, vz, nc, nti = k.shape
    for e in range(nti):
        k[..., e] = ifft1c(k[..., e].contiguous().to(dev), dim=0).cpu()
    support = np.asarray(k[0, :, :, 0, :] != 0).transpose(2, 0, 1)        # (TI, Vy, Vz)

    csm = np.load(root / 'sensmaps.npy')                                     # (x, y, z, coil)
    brain = np.load(root / 'brain_mask.npy').astype(bool)
    ref = np.load(root / 'reference.npy')                                    # (x, y, z, TI)

    # One k-space scale, from the fully sampled data: max |k| -> 100.
    k_scale = 100.0 / max(float(k[..., e].abs().max()) for e in range(nti))
    # The reference's own scale: its brain p99 onto that of the zero-filled adjoint (coil RSS).
    vals = []
    bm = torch.from_numpy(brain)
    for e in range(nti):
        for x0 in range(0, X, 16):
            blk = k[x0:x0 + 16, :, :, :, e].permute(0, 3, 1, 2).to(dev)
            rss = ifft2c(blk).abs().pow(2).sum(1).sqrt()
            vals.append(rss[bm[x0:x0 + 16].to(dev)].float().cpu())
    adj_p = float(np.percentile(torch.cat(vals).numpy(), 99.0))
    r = np.abs(ref)[brain].reshape(-1)
    r = r[np.isfinite(r) & (r > 0)]
    ref_p = float(np.percentile(r.astype(np.float32), 99.0))
    ref_scale = k_scale * adj_p / ref_p
    reference = np.ascontiguousarray((ref * ref_scale).astype(np.complex64).transpose(0, 3, 1, 2))
    del ref, r, vals

    if mask is None:
        m, mfile = support, 'none (the k-space support)'
    else:
        p = mask_path(mask)
        m, mfile = load_cpd_mask(p), p.name
        if m.shape != support.shape:
            raise ValueError(f"{p.name}: mask {m.shape} does not fit the data {support.shape}")
        outside = int((m & ~support).sum())
        if outside:
            raise ValueError(f"{p.name} samples {outside} points outside the data's k-space support")
    R = round(vy * vz / int(np.count_nonzero(m[0])), 2)

    # Keep the sampled entries only: (X, N_obs) in the (TI, coil, Vy, Vz) order the loss gathers.
    obs = torch.nonzero(torch.from_numpy(np.broadcast_to(m[:, None], (nti, nc, vy, vz)).copy()).flatten(),
                        as_tuple=True)[0]
    kdata = torch.empty((X, obs.numel()), dtype=torch.complex64)
    for x0 in range(0, X, 16):
        blk = k[x0:x0 + 16].permute(0, 4, 3, 1, 2).reshape(min(16, X - x0), -1)
        kdata[x0:x0 + 16] = blk.index_select(1, obs) * k_scale
    del k

    csm = torch.from_numpy(np.ascontiguousarray(csm.transpose(0, 3, 1, 2)))
    if verbose:
        print(f"[data] {root.name}: {X} x-slices of {vy} x {vz}, {nti} TIs, {nc} coils; mask {mfile} "
              f"-> R = {R:.2f}; {kdata.numel() * 8 / 1e6:.0f} MB of sampled k-space")
    return Volume(kdata=kdata, obs=obs, mask=m, csm=csm, brain=brain, reference=reference, R=R,
                  k_scale=k_scale, ref_scale=ref_scale, mask_file=mfile, root=str(root))
