"""The BrainWeb MPnRAGE phantom this demo reconstructs, regenerated from a seed.

    python -m inr_demo.phantom                     # -> data/brainweb_1p5mm (~1 min on a GPU, 4.4 GB)
    python -m inr_demo.phantom --device cpu        # no usable GPU (~5 min with many cores)
    python -m inr_demo.phantom --verify            # compare what is on disk with the reference
    python -m inr_demo.phantom --check             # physics self-checks of what is on disk

It needs numpy, scipy, torch and nibabel, and downloads BrainWeb's subject 53 labels on first use
(57 MB, no account; or pass --mnc). Everything else it needs is embedded at the end of this file:
the view table's readout counts and flip angles, the scan's k-space support, one 12x12 coil noise
covariance and four fitted scalars, all from a real 1.5 mm MPnRAGE scan. No image or k-space data.

What a volume is
----------------
Grid      160 x 160 x 128 at 1.5 mm (240 x 240 x 192 mm FOV). x = S-I is the fully sampled
          readout and runs inferior -> superior; y = A-P, z = L-R.
Anatomy   BrainWeb's 0.5 mm crisp labels (one-voxel crop, 360 x 432 x 360) centred in a
          480 x 480 x 384 box, the same FOV at 0.5 mm. The image fades to zero over 5 mm at the
          faces where BrainWeb's own box ends (neck, face).
Texture   a seeded Gaussian random field at 0.5 mm, P(f) ~ f^-3 between 1/32 and 1 cycle/mm,
          unit variance: T1 = s T1_label (1 + a_T1 g). a_T1 = 0.062 and the scale s (deep white
          matter at ~905 ms) were fitted to the real scan, together with an imperfect 149 deg
          inversion.
Contrast  the MPnRAGE Bloch recursion: 12 TIs (10 inversion bins of 22 readouts, 2 wait blocks
          of 66), signed m_z sin(fa) at each TI's k-centre readout, on a 1..8000 ms T1 grid,
          interpolated linearly per voxel.
Phase     one smooth background phase shared by every TI (degree-2 polynomial, seeded).
Coils     12 birdcage coils (2 rings x 6 around x), unit RSS. Multiplied in at 0.5 mm BEFORE the
          k-space crop, so the 1.5 mm maps a reconstruction gets are only approximately right,
          as on a scanner (meta.json records that mismatch's power against the noise).
k-space   per TI and coil, a centred orthonormal 3-D FFT at 0.5 mm, cropped to the 1.5 mm grid,
          x sqrt(N_1.5mm / N_0.5mm). Stored on the scan's elliptical k-space support (78.4 % of
          the ky-kz plane, the same for every TI), zero elsewhere. The demo undersamples it with
          a CPD mask when it loads it (data/cpd_masks/).
Noise     complex Gaussian with the scan's 12x12 coil covariance Psi, scaled to its in-brain
          per-sample SNR of 15.36:
              SNR = mean in-brain |GT| / sqrt(mean_brain s^T Psi conj(s))
          drawn (numpy PCG64) only at the stored points.
Reference the inverse FFT of the cropped COIL-FREE image: noise-free ground truth.

Layout of --out (default data/brainweb_1p5mm)
---------------------------------------------
    kspace.npy      (160,160,128,12,12) complex64  (x, y, z, coil, TI), k-space on all axes
    sensmaps.npy    (160,160,128,12)    complex64  (x, y, z, coil), unit RSS
    reference.npy   (160,160,128,12)    complex64  noise-free ground truth (x, y, z, TI)
    brain_mask.npy  (160,160,128)       bool       labels {CSF, GM, WM}
    labels.npy      (160,160,128)       int8       BrainWeb label per voxel
    meta.json                                      everything above, as numbers
Centred FFT convention: fftshift(fftn(ifftshift(a)), norm='ortho').

Cost and reproducibility
------------------------
Measured: ~1 min and ~9 GB of GPU memory on an H100; on a CPU ~5 min with 64 threads and ~20 GB
of RAM. Seeds are fixed (texture 1, phase 0, noise 2) and the random draws happen on the CPU with
numpy PCG64. --verify compares every array with the reference values embedded below:
    exact             byte-identical to the reference
    within tolerance  round-off only: fixed-position probes deviate by less than 1e-4
A different random draw reads ~0.5 on the same scale, so a failure means a different dataset.
The reference was made with numpy 1.24.0, scipy 1.15.3, torch 2.1.2+cu118 on an H100. numpy does
not promise a stable random stream across versions; if one ever changes, --verify will say so.

Data source and citation
------------------------
Anatomy: BrainWeb (https://brainweb.bic.mni.mcgill.ca/), 20 anatomical models, subject 53,
discrete model. It is downloaded rather than shipped because BrainWeb's pages state no
redistribution terms. BrainWeb asks that published work cite:
    C.A. Cocosco, V. Kollokian, R.K.-S. Kwan, A.C. Evans. BrainWeb: Online Interface to a 3D
        MRI Simulated Brain Database. NeuroImage 5(4), part 2/4, S425, 1997.
    R.K.-S. Kwan, A.C. Evans, G.B. Pike. MRI simulation-based evaluation of image-processing
        and classification methods. IEEE TMI 18(11):1085-97, 1999.
    R.K.-S. Kwan, A.C. Evans, G.B. Pike. An Extensible MRI Simulator for Post-Processing
        Evaluation. VBC'96, LNCS 1131, 135-140, 1996.
    D.L. Collins, A.P. Zijdenbos, V. Kollokian, J.G. Sled, N.J. Kabani, C.J. Holmes, A.C.
        Evans. Design and Construction of a Realistic Digital Brain Phantom. IEEE TMI
        17(3):463-468, 1998.
and, for the 20 models, B. Aubert-Broche et al., "A new improved version of the realistic
digital brain phantom" (NeuroImage 2006) and "20 new digital brain phantoms for creation of
validation image data bases" (IEEE TMI 2006).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import lzma
import math
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy
import scipy.fft as sfft
import torch
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(os.environ.get('INR_DEMO_DATA', REPO / 'data' / 'brainweb_1p5mm'))

VERSION = 1
BOX = (480, 480, 384)                  # 0.5 mm over the 240 x 240 x 192 mm FOV
GRID = (160, 160, 128)                 # 1.5 mm
FOV_MM = (240.0, 240.0, 192.0)
VOXEL_MM = 0.5
SRC_SHAPE = (360, 432, 360)            # BrainWeb's labels after the 1-voxel crop
TAPER_VOX = 10                         # 5 mm fade at BrainWeb's own box faces
T1_MAX = 8000                          # signal table 1..T1_MAX ms in 1 ms steps
N_COILS = 12
N_TI = 12
BRAIN_LABELS = (1, 2, 3)               # CSF, grey matter, white matter
WORKERS = os.cpu_count() or 8
TEXTURE_SEED, PHASE_SEED, NOISE_SEED = 1, 0, 2
# The sequence, ms. Readout counts and flip angles come with the embedded inputs.
SEQUENCE = dict(small_TR=6.8, initial_gap=5.0, n_rep_for_steady_state=8)
# Largest relative deviation --verify accepts; round-off across numpy/torch versions and devices
# measured 2.9e-6, a different random draw ~0.5.
TOLERANCE = 1e-4

BRAINWEB_URL = ('https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=subject53_crisp'
                '&format_value=minc&zip_value=none&download_for_real=%5BStart+download%5D')
MNC_NAME = 'subject53_crisp_v.mnc'

DEFAULT_T1 = {0: 0.0, 1: 4000.0, 2: 1800.0, 3: 1100.0, 4: 350.0, 5: 1400.0, 6: 1400.0, 7: 500.0,
              8: 1600.0, 9: 1000.0, 10: 1200.0, 11: 450.0}     # ms, BrainWeb's labels
DEFAULT_PD = {0: 0.0, 1: 1.00, 2: 0.86, 3: 0.77, 4: 1.00, 5: 0.90, 6: 0.90, 7: 0.15, 8: 0.95,
              9: 0.75, 10: 0.75, 11: 0.70}
# 0 background, 1 CSF, 2 GM, 3 WM, 4 fat, 5 muscle, 6 muscle/skin, 7 skull, 8 vessels,
# 9 connective tissue, 10 dura, 11 bone marrow


def device(name=None):
    return torch.device(name or ('cuda' if torch.cuda.is_available() else 'cpu'))


# ---- embedded inputs -------------------------------------------------------------------

def pack_inputs(inputs: dict) -> str:
    """The text between the markers at the end of this file (see unpack_inputs)."""
    buf = io.BytesIO()
    np.savez(buf, support=np.packbits(inputs['support']),
             support_shape=np.asarray(inputs['support'].shape),
             psi=np.asarray(inputs['psi'], np.complex128),
             params=np.frombuffer(json.dumps(inputs['params']).encode(), np.uint8),
             manifest=np.frombuffer(json.dumps(inputs['manifest']).encode(), np.uint8))
    text = base64.b85encode(lzma.compress(buf.getvalue(), preset=9)).decode()
    return '\n'.join(text[i:i + 100] for i in range(0, len(text), 100))


def unpack_inputs() -> dict:
    """{'support': (ky, kz) bool, 'psi': (12, 12) complex128, 'params': dict, 'manifest': dict}"""
    z = np.load(io.BytesIO(lzma.decompress(base64.b85decode(''.join(_EMBEDDED.split())))))
    shape = tuple(int(n) for n in z['support_shape'])
    return {'support': np.unpackbits(z['support'], count=math.prod(shape)).reshape(shape).astype(bool),
            'psi': z['psi'],
            'params': json.loads(z['params'].tobytes()),
            'manifest': json.loads(z['manifest'].tobytes())}


# ---- BrainWeb labels -------------------------------------------------------------------

def read_mnc(path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj).astype(np.int8)          # (362, 434, 362)


def array_sha256(a) -> str:
    """SHA-256 of an array's contents in C order (not of its file)."""
    a = np.asarray(a)
    h = hashlib.sha256()
    h.update(memoryview(a).cast('B') if a.flags.c_contiguous else a.tobytes(order='C'))
    return h.hexdigest()


def resolve_mnc(folder: Path, mnc=None) -> Path:
    """The labels file: --mnc, or a copy in `folder`, or a download into `folder`. Its decoded
    labels must hash to the reference, whatever the file's own bytes look like."""
    path = Path(mnc) if mnc else Path(folder) / MNC_NAME
    if not path.exists():
        if mnc:
            raise SystemExit(f"--mnc {path} does not exist")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        print(f"[phantom] downloading BrainWeb subject 53 (57 MB) to {path}\n          {BRAINWEB_URL}",
              flush=True)
        try:
            with urllib.request.urlopen(BRAINWEB_URL, timeout=120) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"BrainWeb download failed ({exc}). Download the MINC file of "
                             f"subject53_crisp by hand and pass it with --mnc.")
        tmp.rename(path)
    want = unpack_inputs()['manifest']['labels_sha256']
    got = array_sha256(read_mnc(path))
    if got != want:
        raise SystemExit(f"{path}: labels do not match the reference (sha256 {got[:16]}..., want "
                         f"{want[:16]}...). BrainWeb warns its files can change; this phantom "
                         f"cannot be reproduced from a different label set.")
    return path


def place_labels(mnc):
    """(BOX int8 labels, the slices BrainWeb's block occupies, fraction of its rim that is tissue)."""
    lab = read_mnc(mnc)
    rim = np.ones(lab.shape, bool)
    rim[1:-1, 1:-1, 1:-1] = False
    rim_tissue = float((lab[rim] > 0).mean())
    lab = np.ascontiguousarray(lab[1:-1, 1:-1, 1:-1])
    assert lab.shape == SRC_SHAPE, lab.shape
    off = [(b - s) // 2 for b, s in zip(BOX, SRC_SHAPE)]
    sl = tuple(slice(o, o + s) for o, s in zip(off, SRC_SHAPE))
    box = np.zeros(BOX, np.int8)
    box[sl] = lab
    return box, sl, rim_tissue


def grid_index(n_src: int, n_tgt: int) -> np.ndarray:
    """Source voxel each target voxel sits on (a centred crop keeps the origin at n//2)."""
    f = n_src / n_tgt
    return np.clip(np.round((np.arange(n_tgt) - n_tgt // 2) * f + n_src // 2).astype(int),
                   0, n_src - 1)


# ---- centred FFTs on the device ------------------------------------------------------

def fft3c(a):
    d = (0, 1, 2)
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(a, dim=d), dim=d, norm='ortho'), dim=d)


def ifft3c(a):
    d = (0, 1, 2)
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(a, dim=d), dim=d, norm='ortho'), dim=d)


def kcrop(img, grid=GRID):
    """Centred k-space crop of fft3c(img), x sqrt(N_tgt/N_src) so intensities survive the regrid."""
    k = fft3c(img)
    sl = tuple(slice(n // 2 - t // 2, n // 2 - t // 2 + t) for n, t in zip(img.shape, grid))
    return k[sl] * float(math.sqrt(math.prod(grid) / math.prod(img.shape)))


def to_grid(img, grid=GRID):
    """Band-limit and resample a 0.5 mm image onto `grid` (same FOV)."""
    return ifft3c(kcrop(img, grid))


# ---- the 0.5 mm box --------------------------------------------------------------------

def taper_vectors(sl, width=TAPER_VOX):
    """Per-axis windows: 1 inside BrainWeb's block, a raised-cosine ramp to 0 at its faces."""
    out = []
    for n, s in zip(BOX, sl):
        w = np.zeros(n, np.float32)
        w[s] = 1.0
        ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(width) + 0.5) / width)).astype(np.float32)
        w[s.start:s.start + width] = ramp
        w[s.stop - width:s.stop] = ramp[::-1]
        out.append(w)
    return out


def smooth_phase(shape, head, seed: int):
    """Degree-2 polynomial phase over [-1, 1]^3, scaled to 1 rad std over the head."""
    rng = np.random.default_rng(seed)
    coords = [np.linspace(-1, 1, n, dtype=np.float32) for n in shape]
    x, y, z = np.meshgrid(*coords, indexing='ij', sparse=True)
    basis = [x, y, z, x * x, y * y, z * z, x * y, x * z, y * z]
    coef = rng.normal(0.0, 1.0, len(basis))
    phi = np.zeros(shape, dtype=np.float32)
    for c, b in zip(coef, basis):
        phi += np.float32(c) * b
    phi -= np.float32(phi[head].mean())
    scale = 1.0 / float(phi[head].std())
    phi *= np.float32(scale)
    return phi, {'basis': 'x y z x2 y2 z2 xy xz yz on [-1,1]^3', 'coef': coef.tolist(),
                 'scale': scale, 'std_over_head_rad': 1.0, 'seed': seed}


def texture_fields(n, seed=TEXTURE_SEED, f_lo=1 / 32, f_hi=1.0):
    """n independent zero-mean unit-variance Gaussian random fields on BOX, power ~ f^-3 for
    f_lo <= |f| <= f_hi cycles/mm (equal variance per octave). Drawn on the CPU (numpy PCG64)
    so the draw does not depend on the device; field k is the same whatever n is."""
    rng = np.random.default_rng(seed)
    fx = np.fft.fftfreq(BOX[0], d=VOXEL_MM).astype(np.float32)
    fy = np.fft.fftfreq(BOX[1], d=VOXEL_MM).astype(np.float32)
    fz = np.fft.rfftfreq(BOX[2], d=VOXEL_MM).astype(np.float32)
    f = np.sqrt(fx[:, None, None] ** 2 + fy[None, :, None] ** 2 + fz[None, None, :] ** 2)
    amp = np.where((f >= f_lo) & (f <= f_hi), np.maximum(f, f_lo) ** -1.5, 0).astype(np.float32)
    del f
    fields = []
    for _ in range(n):
        w = rng.standard_normal(BOX, dtype=np.float32)
        g = sfft.irfftn(sfft.rfftn(w, workers=WORKERS) * amp, s=BOX, workers=WORKERS).astype(np.float32)
        g -= g.mean()
        g /= g.std()
        fields.append(g)
    return fields


# ---- contrast ----------------------------------------------------------------------------

def signal_table(refoc_deg: float, view: dict):
    """((12, T1_MAX) signed m_z sin(fa) on the T1 grid 1..T1_MAX ms, meta).

    The inversion-recovery recursion over one big TR, repeated to steady state and recorded at
    every readout of the last repetition; each TI reads its k-centre readout.
    """
    fa = np.repeat(np.asarray(view['flips'], dtype=np.float64),
                   [view['n_per_bin']] * view['n_bin'] + [view['n_wait_acq']] * view['n_wait'])
    small_tr, gap = SEQUENCE['small_TR'], SEQUENCE['initial_gap']
    n_rep = SEQUENCE['n_rep_for_steady_state']
    tau = gap + small_tr * np.arange(fa.size, dtype=np.float64)
    centre_readout = int(np.ceil(view['n_per_bin'] / 2))
    centre = [i * view['n_per_bin'] + centre_readout - 1 for i in range(view['n_bin'])]
    centre += [view['n_bin'] * view['n_per_bin'] + j * view['n_wait_acq'] + view['n_wait_acq'] // 2
               for j in range(view['n_wait'])]

    t1 = np.arange(1, T1_MAX + 1, dtype=np.float64).reshape(-1, 1)
    refoc = np.full_like(t1, float(refoc_deg))
    m_z = np.ones_like(t1, dtype=np.float32)
    bank = np.zeros((fa.size, T1_MAX, 1), dtype=np.float32)
    for rep in range(n_rep):
        m_z = m_z * np.cos(np.deg2rad(refoc))
        m_z = 1 - (1 - m_z) * np.exp(-gap / t1)
        for j, flip in enumerate(fa):
            if rep == n_rep - 1:
                bank[j] = m_z * np.sin(np.deg2rad(flip))
            m_z = m_z * np.cos(np.deg2rad(flip))
            m_z = 1 - (1 - m_z) * np.exp(-small_tr / t1)
    table = np.ascontiguousarray(bank[centre, :, 0], dtype=np.float32)       # (12, T1_MAX)
    meta = {'small_TR': float(small_tr), 'n_per_bin': view['n_per_bin'],
            'n_wait_acq': view['n_wait_acq'], 'tau_ms': tau[centre].tolist(),
            'fa_deg': fa[centre].tolist(), 'refoc_deg': float(refoc_deg), 't1_grid_ms': [1, T1_MAX]}
    return table, meta


class Phantom:
    """The textured 0.5 mm phantom on the device, one TI image at a time."""

    def __init__(self, table, mnc, a_t1: float, a_pd: float, t1_scale: float, dev):
        self.dev = dev
        labels, sl, self.rim_tissue = place_labels(mnc)
        self.labels, self.block = labels, sl
        head = labels > 0
        n_fields = 2 if a_pd != 0 else (1 if a_t1 != 0 else 0)
        fields = texture_fields(n_fields) if n_fields else []
        phi, self.phase_meta = smooth_phase(BOX, head, PHASE_SEED)

        t1_lut = torch.tensor([DEFAULT_T1[i] for i in range(len(DEFAULT_T1))], dtype=torch.float32)
        pd_lut = torch.tensor([DEFAULT_PD[i] for i in range(len(DEFAULT_PD))], dtype=torch.float32)
        lab = torch.from_numpy(labels.astype(np.int64))
        t1 = t1_lut[lab].to(dev) * float(t1_scale)
        pd = pd_lut[lab].to(dev)
        del lab
        if a_t1 != 0:
            t1 = t1 * (1 + float(a_t1) * torch.from_numpy(fields[0]).to(dev))
        if a_pd != 0:
            pd = pd * (1 + float(a_pd) * torch.from_numpy(fields[1]).to(dev))
        del fields
        tissue = torch.from_numpy(head).to(dev)
        self.t1_clipped = float(((t1 < 1) | (t1 > T1_MAX))[tissue].float().mean())
        self.pd_clipped = float((pd < 0)[tissue].float().mean())
        del tissue
        t1 = t1.clamp(1, T1_MAX)
        pd = pd.clamp_min(0)
        idx = t1 - 1                                  # T1 grid starts at 1 ms, 1 ms steps
        self.i0 = idx.floor().long().clamp(0, T1_MAX - 2)
        self.frac = (idx - self.i0).float()
        del idx, t1
        wx, wy, wz = (torch.from_numpy(w).to(dev) for w in taper_vectors(sl))
        self.pd = pd * wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        phi_t = torch.from_numpy(phi).to(dev)
        self.carrier = torch.polar(torch.ones_like(phi_t), phi_t)
        del phi_t
        self.table_t = torch.from_numpy(table).to(dev)

    def image(self, e: int):
        """(BOX) complex64 image of TI e on the device."""
        tab = self.table_t[e]
        sig = tab[self.i0] * (1 - self.frac) + tab[self.i0 + 1] * self.frac
        return (self.pd * sig) * self.carrier

    def indicator(self, labels):
        return torch.from_numpy(np.isin(self.labels, labels)).to(self.dev).to(torch.complex64)


# ---- coils -------------------------------------------------------------------------------

def _birdcage_axes(grid, dev, dtype):
    nx, ny, nz = grid
    X = ((torch.arange(nx, dtype=dtype, device=dev) - nx / 2) / (nx / 2)).view(-1, 1, 1)
    Y = ((torch.arange(ny, dtype=dtype, device=dev) - ny / 2) / (ny / 2)).view(1, -1, 1)
    Z = ((torch.arange(nz, dtype=dtype, device=dev) - nz / 2) / (nz / 2)).view(1, 1, -1)
    return X, Y, Z


def birdcage_coil(c, grid, r, axes, nc=N_COILS, nzz=6, eps=1e-3):
    """Coil c of sigpy.mri.birdcage_maps' formula, BEFORE its division by the RSS. sigpy's
    (nz, ny, nx) is our (x, y, z), so the rings sit along x (S-I), around the head. `eps`
    softens 1/rr where a coil sits exactly on a grid point."""
    X, Y, Z = axes
    coilx = r * math.cos(c * (2 * math.pi / nzz))
    coily = r * math.sin(c * (2 * math.pi / nzz))
    coilz = math.floor(c / nzz) - 0.5 * (math.ceil(nc / nzz) - 1)
    phs = -(c + math.floor(c / nzz)) * (2 * math.pi / nzz)
    xco, yco, zco = Z - coilx, Y - coily, X - coilz
    rr = torch.sqrt(xco ** 2 + yco ** 2 + zco ** 2 + eps ** 2)
    return torch.polar(1 / rr, torch.atan2(xco, -yco).expand_as(rr) + phs)


class Coils:
    """Unit-RSS birdcage maps on `grid`, built one coil at a time: at 0.5 mm all twelve are
    8.5 GB. The RSS is reduced from the stacked |map|^2 exactly as a stack of maps would be, so
    coil(c) is bit-identical to maps[c] / sqrt((|maps|^2).sum(0))."""

    def __init__(self, grid, r, dev, dtype=torch.float32):
        self.grid, self.r = grid, float(r)
        self.axes = _birdcage_axes(grid, dev, dtype)
        p2 = torch.empty((N_COILS, *grid), dtype=dtype, device=dev)
        for c in range(N_COILS):
            p2[c] = birdcage_coil(c, grid, self.r, self.axes).abs() ** 2
        self.rss = torch.sqrt(p2.sum(0))
        del p2

    def coil(self, c):
        return birdcage_coil(c, self.grid, self.r, self.axes) / self.rss

    def stack(self):
        return torch.stack([self.coil(c) for c in range(N_COILS)])


# ---- noise -------------------------------------------------------------------------------

def combined_variance(maps, psi):
    """Per-voxel variance of sum_c conj(s_c) n_c, i.e. s^T Psi conj(s)."""
    P = torch.as_tensor(psi, dtype=maps.dtype, device=maps.device)
    flat = maps.reshape(maps.shape[0], -1)
    return torch.real((flat * (P @ flat.conj())).sum(0)).reshape(maps.shape[1:])


def draw_noise(shape, psi_scaled, rng):
    """Complex Gaussian rows (..., nc) whose estimator (v^H v)/N reproduces psi_scaled."""
    L = np.linalg.cholesky(np.conj(psi_scaled))                    # E[n n^H] = conj(Psi)
    z = (rng.standard_normal(shape, dtype=np.float32)
         + 1j * rng.standard_normal(shape, dtype=np.float32)) / np.float32(math.sqrt(2))
    return (z.astype(np.complex64) @ L.T.astype(np.complex64)).astype(np.complex64)


# ---- generation --------------------------------------------------------------------------

def checksum(k) -> list:
    s = np.asarray(k[::7, ::7, ::7])
    return [float(np.abs(s).astype(np.float64).sum()), float(s.real.astype(np.float64).sum())]


def generate(out: Path, mnc, dev, force: bool = False) -> None:
    out = Path(out)
    if (out / 'meta.json').exists() and not force:
        raise SystemExit(f"{out} already holds a phantom (--force overwrites it)")
    out.mkdir(parents=True, exist_ok=True)
    need = 1.1 * math.prod(GRID) * N_COILS * N_TI * 8 / 1e9 + 1
    free = shutil.disk_usage(out).free / 1e9
    if free < need:
        raise SystemExit(f"only {free:.1f} GB free at {out}; the phantom needs ~{need:.0f} GB")
    t0 = time.perf_counter()
    inputs = unpack_inputs()
    p = inputs['params']
    support = inputs['support']
    psi = inputs['psi']
    a_t1, a_pd, t1_scale, refoc = p['a_t1'], p['a_pd'], p['t1_scale'], p['refoc_deg']
    r, snr = p['coil_r'], p['snr_target']
    table, contrast = signal_table(refoc, p['view'])
    ph = Phantom(table, mnc, a_t1, a_pd, t1_scale, dev)
    print(f"[phantom] a_T1 {a_t1:.4f}, T1 x {t1_scale:.3f}, inversion {refoc:.0f} deg, coil r {r}, "
          f"SNR {snr:.2f}; 0.5 mm phantom built ({time.perf_counter() - t0:.0f} s)", flush=True)

    coils05 = Coils(BOX, r, dev)
    maps = Coils(GRID, r, dev).stack()                             # (coil, x, y, z) at 1.5 mm
    assert torch.isfinite(coils05.rss).all() and torch.isfinite(maps.real).all()
    iy, iz = np.nonzero(support)
    iy_t, iz_t = torch.from_numpy(iy).to(dev), torch.from_numpy(iz).to(dev)

    gt = np.empty((*GRID, N_TI), np.complex64)
    clean, mism, energy = [], 0.0, 0.0
    for e in range(N_TI):
        img = ph.image(e)
        g = to_grid(img)
        gt[..., e] = g.cpu().numpy()
        ce = torch.empty((GRID[0], iy.size, N_COILS), dtype=torch.complex64, device=dev)
        for c in range(N_COILS):
            kc = kcrop(coils05.coil(c) * img)[:, iy_t, iz_t]
            km = fft3c(maps[c] * g)[:, iy_t, iz_t]
            mism += float((kc - km).abs().pow(2).sum())
            energy += float(kc.abs().pow(2).sum())
            ce[:, :, c] = kc
            del kc, km
        clean.append(ce.cpu().numpy())
        del img, g, ce
        print(f"[phantom] TI {e + 1:2d}/{N_TI} ({time.perf_counter() - t0:.0f} s)", flush=True)
    del coils05

    brain = (to_grid(ph.indicator(BRAIN_LABELS)).real >= 0.5).cpu().numpy()
    S = float(np.mean([np.abs(gt[..., e])[brain].mean() for e in range(N_TI)]))
    q = combined_variance(maps, psi).cpu().numpy()
    alpha2 = (S / snr) ** 2 / float(q[brain].mean())
    psi_scaled = alpha2 * psi
    rng = np.random.default_rng(NOISE_SEED)
    kspace = np.zeros((*GRID, N_COILS, N_TI), np.complex64)
    noise_power, n_samples = 0.0, 0
    for e in range(N_TI):
        n = draw_noise(clean[e].shape, psi_scaled, rng)
        noise_power += float(np.sum(np.abs(n) ** 2))
        n_samples += n.size
        ke = kspace[..., e]
        ke[:, iy, iz, :] = clean[e] + n
        assert np.all(ke[:, iy, iz, :] != 0), "a stored point is exactly zero"
    del clean
    mismatch_ratio = mism / noise_power
    print(f"[phantom] noise alpha^2 {alpha2:.4g}; coil-model mismatch / noise power "
          f"{mismatch_ratio:.2e} ({time.perf_counter() - t0:.0f} s)", flush=True)

    np.save(out / 'kspace.npy', kspace)
    ck = checksum(kspace)
    del kspace
    np.save(out / 'sensmaps.npy', np.ascontiguousarray(np.moveaxis(maps.cpu().numpy(), 0, -1)))
    np.save(out / 'reference.npy', gt)
    np.save(out / 'brain_mask.npy', brain)
    ix = [grid_index(n_src, n_tgt) for n_src, n_tgt in zip(BOX, GRID)]
    np.save(out / 'labels.npy', ph.labels[np.ix_(*ix)].astype(np.int8))

    meta = {
        'grid': list(GRID), 'voxel_mm': FOV_MM[0] / GRID[0], 'fov_mm': list(FOV_MM),
        'axes': 'x = S-I (readout, inferior -> superior), y = A-P, z = L-R',
        'box_0p5mm': list(BOX), 'brainweb_block': [[s.start, s.stop] for s in ph.block],
        'taper_mm': TAPER_VOX * VOXEL_MM, 'rim_tissue_fraction': ph.rim_tissue,
        'texture': {'seed': TEXTURE_SEED, 'spectrum': 'f^-3, 1/32..1 cycle/mm', 'a_t1': a_t1,
                    'a_pd': a_pd, 't1_clipped_fraction': ph.t1_clipped,
                    'pd_clipped_fraction': ph.pd_clipped},
        't1_scale': t1_scale,
        'T1_ms': {int(k): float(v) * t1_scale for k, v in DEFAULT_T1.items()},
        'PD': {int(k): float(v) for k, v in DEFAULT_PD.items()},
        'contrast': contrast,
        'phase': ph.phase_meta,
        'coils': {'model': 'sigpy birdcage, 2 rings x 6, ring axis x, unit RSS', 'r': r},
        'sampling': {'stored': 'the scan\'s elliptical k-space support, every TI',
                     'support_fraction': float(support.mean()),
                     'R_support': float(support.size / support.sum())},
        'noise': {'seed': NOISE_SEED, 'alpha2': alpha2, 'snr_target': snr,
                  'snr_definition': 'mean in-brain |GT| over 12 TIs / sqrt(mean_brain '
                                    's^T Psi conj(s)), per sample',
                  'signal_inbrain_mean': S, 'rms_complex_per_sample': math.sqrt(noise_power / n_samples),
                  'psi_real': np.real(psi).tolist(), 'psi_imag': np.imag(psi).tolist()},
        'model_mismatch_over_noise_power': mismatch_ratio,
        'brain_fraction': float(brain.mean()), 'checksum_k_7': ck,
        'generator': {'version': VERSION, 'numpy': np.__version__, 'scipy': scipy.__version__,
                      'torch': torch.__version__, 'device': str(dev)},
        'created': time.strftime('%Y-%m-%d %H:%M'),
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    peak = (f", peak GPU memory {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB"
            if dev.type == 'cuda' else '')
    print(f"[phantom] wrote {out} ({time.perf_counter() - t0:.0f} s{peak})", flush=True)


# ---- verification against the reference ---------------------------------------------------

ARRAYS = {'kspace': 'kspace.npy', 'sensmaps': 'sensmaps.npy', 'reference': 'reference.npy',
          'brain_mask': 'brain_mask.npy', 'labels': 'labels.npy'}


def _arrays(out: Path) -> dict:
    return {n: np.load(Path(out) / f, mmap_mode='r') for n, f in ARRAYS.items()}


def _probes(arrays: dict, support) -> dict:
    """Complex values at fixed places: they separate round-off from a different draw."""
    k, gt = arrays['kspace'], arrays['reference']
    iy, iz = np.nonzero(support)
    pk = [k[GRID[0] * (e + 1) // (N_TI + 2), iy[i], iz[i], e, e]
          for e in range(N_TI) for i in np.linspace(0, iy.size - 1, 8).astype(int)]
    xs, ys, zs = (np.linspace(n // 4, 3 * n // 4, m).astype(int) for n, m in zip(GRID, (4, 4, 6)))
    pg = [gt[x, y, z, i % N_TI] for i, (x, y, z) in enumerate(
        (x, y, z) for x in xs for y in ys for z in zs)]
    return {'k': np.asarray(pk, np.complex64), 'gt': np.asarray(pg, np.complex64)}


def compute_manifest(out: Path, mnc) -> dict:
    """The reference values --verify compares against, from a dataset known to be right."""
    arrays = _arrays(out)
    return {'labels_sha256': array_sha256(read_mnc(mnc)),
            'reference_stack': f"numpy {np.__version__}, scipy {scipy.__version__}, "
                               f"torch {torch.__version__}, NVIDIA H100 (cuda)",
            'sha256': {n: array_sha256(a) for n, a in arrays.items()},
            'probes': {n: base64.b85encode(p.tobytes()).decode()
                       for n, p in _probes(arrays, unpack_inputs()['support']).items()}}


def verify(out: Path) -> str:
    """'exact', 'within tolerance', or raises."""
    man = unpack_inputs()['manifest']
    if 'sha256' not in man:
        raise SystemExit("this copy of the file has no reference values to verify against")
    arrays = _arrays(out)
    print(f"[verify] {out}")
    differ = [n for n, a in arrays.items() if array_sha256(a) != man['sha256'][n]]
    if not differ:
        print("  exact: every array is byte-identical to the reference")
        return 'exact'
    hard = [n for n in differ if n in ('brain_mask', 'labels')]
    if hard:
        raise SystemExit(f"[verify] {hard} differ from the reference")
    dev = 0.0
    for n, p in _probes(arrays, unpack_inputs()['support']).items():
        want = np.frombuffer(base64.b85decode(man['probes'][n]), np.complex64)
        floor = np.median(np.abs(want))
        dev = max(dev, float(np.max(np.abs(p - want) / np.maximum(np.abs(want), floor))))
    print(f"  {differ} differ from the reference ({man['reference_stack']}); largest relative "
          f"deviation at the probes {dev:.2e} (tolerance {TOLERANCE:.0e})")
    if dev > TOLERANCE:
        raise SystemExit(f"[verify] deviation {dev:.2e} is above tolerance: not round-off")
    print("  within tolerance")
    return 'within tolerance'


def check(out: Path, dev) -> None:
    """What is on disk is what generate() meant, from the files alone."""
    out = Path(out)
    meta = json.loads((out / 'meta.json').read_text())
    support = unpack_inputs()['support']
    fails = []

    def ok(cond, what):
        print(f"  {'PASS' if cond else 'FAIL'}  {what}")
        if not cond:
            fails.append(what)

    print(f"[check] {out}")
    k = np.load(out / 'kspace.npy', mmap_mode='r')
    stored = np.asarray(k[0, :, :, 0, :]) != 0
    ok(np.array_equal(stored, np.broadcast_to(support[..., None], stored.shape)),
       "k-space is zero except on the support")
    ok(np.allclose(checksum(k), meta['checksum_k_7'], rtol=1e-6), "k-space checksum matches meta.json")
    brain = np.load(out / 'brain_mask.npy')
    ok(0.1 < brain.mean() < 0.3, f"brain mask covers {brain.mean():.1%} of the FOV")
    s = np.load(out / 'sensmaps.npy')
    rss = np.sqrt((np.abs(s) ** 2).sum(-1))
    ok(np.allclose(rss, 1, atol=1e-5), f"coil maps unit RSS (max dev {np.abs(rss - 1).max():.1e})")
    maps = torch.from_numpy(np.moveaxis(s, -1, 0).copy()).to(dev)
    del s, rss
    gt = np.load(out / 'reference.npy')

    # The residual at the stored points against the forward model on the GT is the noise (plus
    # the small 0.5 mm-vs-1.5 mm coil mismatch): its coil covariance must be the scaled Psi and
    # its in-brain combined power the target SNR.
    psi = np.asarray(meta['noise']['psi_real']) + 1j * np.asarray(meta['noise']['psi_imag'])
    want = meta['noise']['alpha2'] * psi
    iy, iz = np.nonzero(support)
    it, jt = torch.from_numpy(iy).to(dev), torch.from_numpy(iz).to(dev)
    v = []
    for e in range(N_TI):
        g = torch.from_numpy(np.ascontiguousarray(gt[..., e])).to(dev)
        pred = torch.stack([fft3c(maps[c] * g)[:, it, jt] for c in range(N_COILS)], -1)
        data = torch.from_numpy(np.asarray(k[..., e])[:, iy, iz, :]).to(dev)
        v.append((data - pred).reshape(-1, N_COILS).cpu().numpy())
    v = np.concatenate(v)
    est = (v.conj().T @ v) / v.shape[0]
    dr = np.real(np.diag(est)) / np.real(np.diag(want))
    ok(np.all(np.abs(dr - 1) < 0.02), f"residual coil variances / target: {dr.min():.3f}..{dr.max():.3f}")
    rho = lambda P: np.abs(P) / np.sqrt(np.outer(np.real(np.diag(P)), np.real(np.diag(P))))
    off = ~np.eye(N_COILS, dtype=bool)
    ok(np.max(np.abs(rho(est) - rho(want))[off]) < 0.02, "residual coil correlations == Psi's")
    q = combined_variance(maps, est).cpu().numpy()
    S = np.mean([np.abs(gt[..., e])[brain].mean() for e in range(N_TI)])
    snr = float(S / math.sqrt(q[brain].mean()))
    ok(abs(snr / meta['noise']['snr_target'] - 1) < 0.02,
       f"in-brain SNR {snr:.3f} (target {meta['noise']['snr_target']:.3f})")
    ok(meta['model_mismatch_over_noise_power'] < 0.05,
       f"coil-model mismatch / noise power {meta['model_mismatch_over_noise_power']:.2e}")

    # Deep white matter matches the contrast table (the texture is mean-zero and multiplicative).
    labels = np.load(out / 'labels.npy')
    wm = ndi.binary_erosion(labels == 3, iterations=3)
    table, _ = signal_table(meta['contrast']['refoc_deg'], unpack_inputs()['params']['view'])
    t1_wm = DEFAULT_T1[3] * meta['t1_scale']
    lut = np.array([np.interp(t1_wm, np.arange(1, T1_MAX + 1), table[e]) for e in range(N_TI)]) * DEFAULT_PD[3]
    big = np.abs(lut) > 0.05 * np.abs(lut).max()
    ratio = np.array([np.median(np.abs(gt[..., e])[wm]) / abs(lut[e]) for e in range(N_TI)])[big]
    tol = 0.02 + 0.5 * (meta['texture']['a_t1'] + meta['texture']['a_pd'])
    ok(np.all(np.abs(ratio - 1) < tol),
       f"deep-WM median |GT| / table: {ratio.min():.3f}..{ratio.max():.3f} (tol {tol:.3f})")
    if fails:
        raise SystemExit(f"{len(fails)} check(s) FAILED:\n  " + "\n  ".join(fails))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help=f'default {DEFAULT_OUT}')
    ap.add_argument('--device', default=None, help="'cuda', 'cuda:1' or 'cpu' (default: cuda if available)")
    ap.add_argument('--mnc', type=Path, default=None, help=f'a local copy of {MNC_NAME}')
    ap.add_argument('--force', action='store_true', help='overwrite a finished phantom')
    ap.add_argument('--verify', action='store_true', help='only compare what is on disk with the reference')
    ap.add_argument('--check', action='store_true', help='only run the self-checks on what is on disk')
    args = ap.parse_args()

    dev = device(args.device)
    generating = not (args.verify or args.check)
    if not generating and not (args.out / 'meta.json').exists():
        raise SystemExit(f"no phantom under {args.out}: generate it first")
    if generating:
        mnc = resolve_mnc(args.out.parent, args.mnc)
        generate(args.out, mnc, dev, force=args.force)
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    result = None
    if generating or args.verify:
        result = verify(args.out)
    if generating or args.check:
        check(args.out, dev)
    print(f"\nall done{f' (verify: {result})' if result else ''}")


# ---- embedded inputs (the view table's counts, the k-space support, Psi, fitted scalars) ----
_EMBEDDED = """
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;3DS{3|#;y61-q3Zsr8L*?tL^nRM=e{l&lu@Hoiq%}nQqD9kicUPAB?7Nu<pY$@k^o(ZM?
q?DAQs$g>bo`Q$$z3L*kcK>aF{V42{$-CUa_FU)kJL19tZD!<!n{>zBU&uEL{D~9_7$zo793yyg2lwcrQ1D@_^z=9#?{)w8(0c|J
q5~E=njWAKr;HTd2Or;?tX&<oIKMlds!%wrS<>h?ex=CQ&GOA@z}g^vN8Qwe$<!Vn8EOyrBjykNyQFPkkK8A(?FRF<yZ$Q;2(VE+
L*2Ec6@k6IuxrU_K`QV1v856$D#>SuIs=`R6tO3p_V7sR(z`Fd+{bZhwhF_(6k%t9Rrb{h7$Bm1OSnVqFYyi|DZrlxJwvqdGMQO-
A*!cd2EL5RPr`oA6FvMfTs@S7l>Emz|1}Aw4^XHq)&dg5ib;O1X~4RJH<3dgNBKqZ0__EbkBsO-4<{{uM}1bC7~58M4Flm~>`#D0
oL0>ClttzKVY||y*d*x(@=e7#SMu|cR+*XGXn&)G%Jt&Ai)I19tBGObV~!!JdB(ERv{k0*e+)$K$>x9I>hwcW=x#LlOq#%$r~08n
I3F@FGrSQG^OxeS1Z4bu57k(0Po*yg)RaK@yxM;;Q@QYok2ouhpXOMoZKviFgZ-JgQ<A7b^0e!Kx-7t8<N$!JLBu@BFJ+dCk<omH
&(HSx5x`g|G2OU`2bd+$3D+!N43e*}9Hcp%p?o@iFZ%KwIfqm?yXHvMo;p*q=?&itF@ItH%j_0}Jzv5N>+5b;wvgzGX);_r(^n@9
x3)L3RokzZ)kTuj2&$0rPOFbaYsn86T~Qvxyn1VuP|R0=Govptb^V}y1JUcsk1L?+P&caAg8|-t7FLE3WP%+raR8$r4FY8N1v~57
U_%ecc97%_^2N|M1r>M>G_FunDLu-QHuiu9!`(R9i)Ueb2=&ryk6kemD>%R_iHJAiyf%BaBK*#^PU<4cEq5|NpU83;p%4h$yUmT6
W%G99$Pz-}YIzkUi3Fl`>_?tWLBm&(c<AQlsP~+k68x)0{XORL1;{-hxyJdowb5ct^$ZvR!Z<U9Pm>%*`s!@eKKGpfmSLPlYISIg
XdTGf)ZoTmDVeHj6(3lcmDVJR^rQiPe3oOWwB+p67Q971VIg#7&g0I0_RO#A;Ln4i$Gvq3TPK9ayZzgl_Eyz7(WrvBLvej^(Q~N;
Oa0(`S^izJjZ}yry}~8o((jt_d;S_A;?^NJ4{6@&54n?owKU>y^7R2at+DN;S{sieS1<ByjOZzpI`!b#+A{>aVAIvJ{o^sUHSU}i
(wWq<cX_R3x#leFc9sasi^w>ht11exeSL4TWrD5Hs9olc87X@4Gig|}d)_=vt3?{(-|)`=;C*o7x|@()0ng1)O&G5u6!u*KoXw(D
=zaP^%cLn1$qPXa-o6QiiIP#H`H0}OZ8O;N?WE7`%9u+P{S^Me8*lgg|I{#9;T)tT<w%{RoEKHp$^JJh2pneG)>WlXdEL1pl;%&J
o-}dv_1uaU>8RgK;PJ=9fCzo})A@UqXh8xGiuz~ye*(P*(W(^mY&)@$Nb7(F<7<!8@e$!?SG(mEy-&S!cpyM(YzJ1Eq>RoX_2zH~
qfoaHc%_`nFL2?48$6x<UosSt?FL><(nqH<i5zuCChBOQs@}nem_bs3aJe~ObAQ8f7Y?pJX(xN5hc;gVM&dF`XTx16!X+l{*lH6c
{uz6?Dxft(YI)vM%^ndf&1P|=#k`c8=4wW19lkxczxEkeq;YcM`Sq#vcNChg$ianoduM=IWz`#RY5)_dPD{prhiv^SqW{|dc<shM
s=+O<|EEH@wpO+2m3<qnv|T5^+F;kzQqWHT6#a2i#7%c7sn?rH5Y3(}0C+GM$12D^i~D0bVEA(VSb|j#+LTor47_*vuLVy|SZf>_
CAwWF&>*NP7dLJVHt7($jN|2(-{)w`j~<5}C}0F^0^mFKy`JXbe~va}Ha%2ro0<!phR?3_nFGE`-HFzIq5&5!UlY{fr;F`o!_a{~
J?f`Lv<i-;W2K$(OgM$LRHhFGvaMM&;mU&t6DLbOBm7ez&LU<|Mg!eD`$u(}WrER*r-Lg<YwQkuLxQ!LCcP^&q`d`aZf724hc_^X
P31Eoe9~g7@F{0mvoW!w&kCX}iNbppM2EK?-V;y;GO`n4d8A$r=X!?i!YaW_a{4&v!M|-A?JxiEgkp-i7R^aS!|rf*-C37xMRbrS
>^7hSwAsmn7Ef6Hv4X9~>(?l&Vha~()*B7n{o`o+;XRnhWQP!RUfj%4ng<ckZkQ%9g61DNS1{Z`F0m8;^ooMH3a(Ou<>bRV?A#Ti
%`kG5{&k!t(Hh$;9O7@^JXL~hu%@V|cm_t1kz;ejp^QP*4SjYvU`RkNiw1wl`@Nj0rpu6Ed8JzEa%)BHld^p+9jX_|Rl+9b<)iaM
PnCY#O3W1Ts)n_bTur#%DR)`k9MuVyB2OeM?DJe5AWEl}>WbRt2c@*oQoY1-FUD?gfgv*?e{)chl*5A@UEM$@$~a*`ysYV*oirxD
a5RYa^9+ok+{;%!-zkqZ#ezXY#w7DZtkt+&+7PMGb_nZJ#I@b?Ib#!Un>`F0<GPY>QW=^ag-$!;<i+JHkHdqP?iV1dAL<}}B(MGE
9A?k$r$f@__Pevvjt+OZ>HN?tamhF-Kd-lXkFA)Fbh{Awhe@PPSIWJZetyJ$Pu!2<SpC5isR(p;Nq<X-R;84Ma6kuu%=%JysLV(n
8Myh1WVsnnvYOEPw^p-_R3Bnh#}Hkp;0d9nwf?4^PFnfDPjsU{642Ck1M7+Gfaicq#=xxFMichs$elZ12bzNpui+b4<wcow9}ivz
#rxW)egBas4~s!?oEzYB(vN|<MaLf~Vi+^3>li0=^Y0P61_X!6|3t~<meQO^5DNS_S_WS<2t-}826TDVE5}9=@DE1jnm0qiG-Z>z
AL+==G587w>R-ouGt!qr{6+tX$)7;4+)CsEr-qqdVr?BD=Q2mIO-8=44rU>W_GR{Q?(I8~-!F{-l3iW3J^eLH3q{tl5P~KU15YRM
u$<v?pjCoER>D-=y30;htU^#FDzOWqxR9N8&l5NOpy)YL8WJRk)cX<5sp~4wihqZzpNUnZ^8;Nt^Z&6;V1egQGRFg>uH5L!wxVj9
g;vuH%OnEZfw^n(;Vd)_@!nLVJ0Qe^OZU1i|He-Z^}6YoQJtcb7i9%3(6a_W#a8#oVnZvW{?HPrrXVn87}{u&oC0*4>1!6|avWS|
@*gGvDFjoG*1yx-jw8GzPiwtRa<v^E<Dd#o+{#&Nd+bjfTg@<h?dX_#IT;u+I1^WRsy@Ib+0T{m*X!9!PEGlF@No3sqh-SKC?G)`
g{Q%P%Y?AmHsUP$RD#6j;)<Ylqn!Eg8~p$|<{#m1YF5wRn0y5W`X{T|vWJ;PI#5#t!H}qxaj;7`B<N3!EnIX3ncUyaV-7q^IjO0(
C|oU22bVT@&)sHfPYMRg*LFsoD{ef)Pbg^`-`fJh?*`;%Q-MB{knJO}enH9ts^&_?QT&CmRuorU-Obyy0gh+RM9BR)7~>5jDWgY3
sC6)sQQ!tksxRVna;Mk>BN>Nv5P~^CgDr@Ff8OfNdppZt9E^8e!qTy~X~!cID}ZyU3UoUUS?;!)?iEJM8QNv;62_a?MR%)_C|s*V
4tQdqd8g}BM6FGYzHOfGewi}wN2%*pvsl>fds2~rHzvui^-jJ@T|)<a&|}X{YU&_46tcHe(r#zHHy7RD+!}ek4?D4VxHF*%)Fs%@
87Ybb{zqUmEKjV&Rq!g(!NI&W(;3YuRf_=;*~HlBuEO=jB)lWuDo&+Nwf}{DEMLT`>9!2!n(z>tVX9+sm4p1-MW&LCJE`e|Iu&dT
RdvG<$wJ*rv{n=xRTEf*_wQ4ES1Jmqdi!h)*%tb9Xh0#?=eg@00V(K;`_GlQWEnOJL6bbJjf|1HyP}2RB`$kcpf^*D`{Yrri<dd@
0{&FIQBVXXxct)_uAVDCQM9$zw@R%inbIM#RqplFqncg=7C+E@6(>wW)n?!Yk8(S^GBF!_%;ec<;2-igA~n~(Cb(p--(D&cLJV(A
zpNU^O!M~c+K`_;E>2>EjMF8pnjr<<bN%W!>W}LB80Gl9mu}jU$IWdt90jgs%c=P6reIQ!hm9fboe!DTma769c{>b$$p<ZuxRnEI
jxJweI4KpKGAiqf-g3oTj9|vvbPVV&hsWHm6LHHTScsqGaVeZ1@+b=)r9bgXU_X&5PH0@g{^_Xh*;qgP+0i@HyPGOGr3pXc?Rj<H
$4#l`I#bEgiLmO*`CH{NcnCYNN)igdvE0q38N_~BLabnq*&=H5lbj#2vAaAA4pZy3dV@oaJ@x#J2dd$WlmOS@*B?5tCSoy@00_m-
PR_RJC3ZBTSG2|c;3<L_!v+`!sj+sS_>zssHh?h#X!@%rsbHoxk=gHqQrP=s?V#a|)2%T$y*R}{P1=KRR@eqLOc((R5^|!;`myBB
N69qs)APhGqXGtK>%!KN|L@ZZw(udeJ9r=+i*kOt_rpL7J&6r7zF4V9w1NWC)ls&4>E&)ft-iwm4-m~ldr*uNe$Mh1b+{vh_2F{2
A#wzZUQlso^~G!)#<`cyVcgYCV+1R<jp5M5I>R}KcZ5oEG1G){g^goa`V<pCvtK&^jxf=2{+C2nK#1@(!u2`&uT|>j9l7lJYRKn-
^#;pltmhSmM~_;f7ZrAeaQe{bs+O8f=We0Dzfp|1Kp!F~A>U1{JATJoF)pK`Gup_$A#`r-F~3RYPgd6xJkr1}k;T=c)uor3^fJ6e
0vwztAfVdkap^7ig8E+0SgF)=5b%~*wVvT*68MC$;u8zQkHhzX_Z;yk2f+R%9VaZimXU#Jwx+w^(#dXQC?GpdHW1_va)cQvJPkGi
lXu@Zs>Gl~u30Ci2|XSP)3oQ((It9NQK<yl$|+Sf&YSu~-`RQ$+d(5eGH@ClFR;&z>+;gaXlm?WjpkLz)0PLj^tKbugN)TVMiU4O
6CC{dgQgf^o&;1rGY?UdY#;&gcl=R8HPv3s?gBkB*Fc%TMeISGI7<l1!lnm9q2vP-$)|ZV4A+eh*s^!otu~bM?7a3R1vjua{TBXe
au0P=OH(Ff*vd|WbLlN1ezf#<hUdR_s@I9*^~~Y7rFXqJ_uH#Z+%}<X%zntonBC~USBSDZ<O^~3D6a2q&;!jgvy!)SskAaV+;u_m
v*?RmN(hm4rXM8TeNXYTj9}>*zMiGmUpm;?tWljEqt>kI)BMZ}meY=_F#cp5tOBLM7es%mKpW~6E(mW)yn2+qcI>HGXMgvqsSq_t
8BsUYYIvXq10+$<@LgYgVJ%F0{vjiiJ=&wnx6fK}T4FpLxv`bmU-cW!9VviZR9LA9c?9e<d`fzp-p^EkbG34sPVK5rB@~IFsw^XI
LHQS3JFsu$I!wH`T$|GAcAM=Iw3lepy>j~KTMom-V%bq38!G7>rE5%AWQM%=Ab-$X9Ke)Lzux+#Rh=X2`GPLRXiZ~(ke-lOx9V>d
&OFWFAlm<J%e=S|N9cljy^EPwDbUERBz#${;>WdbNFcwwS{IZ#s9<UYd@hi+KA6w7%oEl}>aQHZ^&Lj3yno*r;7>&|7fV6_DE}|L
!lD`U00F2X=tTek#vOs^vBYQl0ssI200dcD
"""

if __name__ == '__main__':
    main()
