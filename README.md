# Implicit neural representations for 3-D multi-contrast MRI: BrainWeb demo

An implicit neural representation (INR) reconstructs an MR image by fitting a coordinate network,
here a multiresolution hash encoding ([tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn))
followed by a small MLP, directly to undersampled multi-coil k-space through the forward model
`mask · FFT · coil maps`. Nothing is learned from other data: one fit per scan. The data here is
an MPnRAGE acquisition, 12 inversion times (TIs) of one 3-D volume, and the network outputs all 12
complex TIs at every coordinate.

This repository is a condensed, self-contained demo of three questions, each in its own notebook,
on a phantom generated from publicly available Brainweb data:

| notebook | question |
|---|---|
| [`1_Method_Comparison.ipynb`](1_Method_Comparison.ipynb) | **Slice-wise, block-wise or fully 3D?** One network per x-slice, per 16 slices, or for the whole volume. Convergence, images, how consistently the slices peak, and through-plane vs in-plane roughness (TV excess). |
| [`2_Regularization.ipynb`](2_Regularization.ipynb) | **What does TV regularization buy each method?** No regularizer, TV 1e-4, TV 3e-4, each method with the TV of its own dimension (2-D, 3-D with a Neumann boundary per block, 3-D). |
| [`3_Gradient_Accumulation.ipynb`](3_Gradient_Accumulation.ipynb) | **Fully 3D on a smaller GPU.** Exact gradient accumulation over slice chunks, including a 3-D TV that couples the chunks (one halo slice per chunk). Exactness, memory and time against chunk size, automatic chunk sizing. |

## Results

Peak in-brain SSIM against the noise-free reference at R = 22 (in brackets: the epoch of the
peak), 1000 epochs, seed 35:

| | no regularizer | TV 1e-4 | TV 3e-4 | train time, TV 3e-4 (H100) | peak GPU memory |
|---|---|---|---|---|---|
| Slice-wise | 0.849 (300) | 0.876 (470) | 0.903 (740) | 11.5 min | 0.2 GB |
| Block-wise (16 slices) | 0.863 (280) | 0.889 (470) | 0.911 (630) | 1.9 min | 2.2 GB |
| Fully 3D | 0.892 (340) | 0.906 (400) | 0.917 (610) | 2.6 min | 23.5 GB, or 3.6 GB in chunks of 16 |

- **Fully 3D > block-wise > slice-wise** at every regularization. TV narrows the gap: fully 3D
  leads slice-wise by 0.042 without a regularizer and by 0.014 at TV 3e-4.
- **Without TV every method overfits the noise**: it peaks around epoch 300 and loses 0.05-0.06
  SSIM by epoch 1000. At TV 3e-4 it loses 0.001-0.002, so when to stop matters much less.
- **Slice-wise fits are rough through-plane**: their 2-D TV never compares neighbouring slices,
  and the independent networks do not agree on them (notebook 1, TV excess).
- **Gradient accumulation is exact**: the chunked gradient equals the full-batch gradient to
  float32 round-off. In chunks of 16 slices, fully 3D trains in 3.6 GB instead of 24 GB, at the
  same speed on an H100.

Each number is one run. Runs are not bit-reproducible (see "How it works"): three runs of fully 3D
at TV 3e-4 with the same seed peaked at 0.917, 0.919 and 0.918, and three of block-wise at
0.9113-0.9114. Differences of ~0.002 between single fully 3D runs are run-to-run spread.

## Requirements

- Linux x86_64 and an NVIDIA GPU of compute capability **≤ 9.0** (RTX 20xx/30xx/40xx, A100, L40,
  H100). The environment uses CUDA 11.8, which cannot compile for Blackwell GPUs (sm_100/sm_120).
  A newer PyTorch/CUDA stack should work but is untested.
- GPU memory: slice-wise and block-wise need a few GB. Fully 3D needs ~24 GB as one batch, and
  fits smaller GPUs by accumulating its gradient over slice chunks; `chunk='auto'`, the default,
  sizes the chunks from the free memory.
- An NVIDIA driver that supports CUDA 11.8 (≥ 520), conda, git.
- Disk: ~10 GB for the environment, 4.4 GB for the phantom, ~1.5 GB per run while it trains
  (~30 MB once scored).

## Installation

tiny-cuda-nn's PyTorch bindings are compiled on your machine against PyTorch's CUDA version, and
that build is where installations fail. The conda environment brings its own CUDA 11.8 compiler,
headers and gcc 11, so no system CUDA toolkit is needed.

```bash
# 1. Python 3.11 and the CUDA 11.8 build toolchain
conda env create -f environment.yml
conda activate inr_demo

# 2. Python packages (PyTorch 2.1.2+cu118 from the PyTorch wheel index)
pip install -r requirements.txt

# 3. tiny-cuda-nn. setuptools < 70 and --no-build-isolation: the build imports pkg_resources.
#    LIBRARY_PATH: the link step needs libcuda.so; the environment ships a stub.
#    TCNN_CUDA_ARCHITECTURES: the compute capability of every GPU you will use, without the dot
#    (e.g. "86;90"); ~4 min per architecture.
pip install "setuptools<70"
LIBRARY_PATH=$CONDA_PREFIX/lib/stubs TCNN_CUDA_ARCHITECTURES=90 pip install --no-build-isolation \
    "git+https://github.com/NVlabs/tiny-cuda-nn/@6ee3546bda615f51abe684ce9edefeb414689135#subdirectory=bindings/torch"

# 4. check
python -c "import torch, tinycudann; print(torch.__version__, torch.cuda.get_device_name())"
```

If the build fails:

| symptom | fix |
|---|---|
| `No module named 'pkg_resources'` | `pip install "setuptools<70"` **and** `--no-build-isolation` |
| `cannot find -lcuda` | `LIBRARY_PATH=$CONDA_PREFIX/lib/stubs` for the build |
| `cannot find -lcudart` / `-lnvrtc` | create the environment from `environment.yml`: it pins every CUDA package to 11.8 |
| `The detected CUDA version (12.x) mismatches ... (11.8)` | `unset CUDA_HOME` (a system CUDA is on the path) |
| `unsupported GNU version! gcc versions later than 11` | activate the environment, which sets `CC` / `CXX` to its gcc 11 |
| `no kernel image is available for execution on the device` | the GPU is not one you compiled for (or is newer than CUDA 11.8 supports): set `CUDA_VISIBLE_DEVICES` to another GPU |

## Data

The undersampling masks are in the repository (`data/cpd_masks/`). The phantom is generated
locally, because BrainWeb does not state terms for redistributing its data:

```bash
python -m inr_demo.phantom            # -> data/brainweb_1p5mm/, ~1 min on a GPU, 4.4 GB
python -m inr_demo.phantom --verify   # byte-for-byte against the reference checksums
```

It downloads BrainWeb's subject 53 anatomical model (57 MB, no account needed; or `--mnc <file>`
for a local copy) and simulates, at 1.5 mm, a 160 × 160 × 128 volume:

- 12-TI MPnRAGE contrast, from a Bloch recursion of the sequence, with within-tissue T1 texture;
- 12 birdcage coil maps;
- complex Gaussian noise with a real scanner's 12 × 12 coil covariance, at that scan's
  in-brain SNR;
- the noise-free reference image, which serves as ground truth;
- the brain mask (CSF, grey and white matter).

The view table, k-space support, noise covariance and four fitted scalars come from a real
1.5 mm MPnRAGE scan and are embedded in `inr_demo/phantom.py`. No image or k-space data from the
scan is included. The generator is seeded, and the module docstring documents every step.

The demo undersamples the phantom 22-fold in (ky, kz) with a complementary Poisson-disc (CPD)
mask: each TI gets its own, nearly disjoint pattern, so the TIs together cover k-space far more
densely than any one does. The x readout is fully sampled. Masks for R = 5.8 to 36 are
included: `load_volume(mask=10.0)`.

`INR_DEMO_DATA` and `INR_DEMO_RUNS` move the phantom and the run cache elsewhere (e.g. to a faster
disk).

## Quickstart

```python
from inr_demo import load_volume, Lab

vol = load_volume()                              # the phantom at R = 22
lab = Lab(vol)                                   # run cache: runs/R22.00/
run = lab.train('fully3d', reg='tv_opt')         # ~3 min on an H100; reused if already trained
res = lab.analyze(run)
print(res['near']['peak'], res['near']['t_star'])   # in-brain SSIM at its peak, and the epoch
```

Lower level: `Reconstructor(vol, x0, x1, 'fully3d', reg_weight=3e-4, chunk='auto')` is one network
on the slices `[x0, x1)`; `.step()` runs one epoch; `.image()` returns its current image.

## How it works

```
inr_demo/
  phantom.py     the phantom generator (standalone; embedded scan statistics)
  data.py        load the phantom, undersample it, keep only the sampled k-space entries
  model.py       hash grid (tiny-cuda-nn) + MLP -> 12 complex TIs per coordinate
  objective.py   k-space MSE and the TVs, and why chunked evaluation is exact
  recon.py       the three methods, Reconstructor (chunks, auto chunk, OOM fallback), reconstruct
  evaluate.py    in-brain SSIM / PSNR on the GPU (scikit-image's definition), near-peak, TV excess
  experiment.py  train + score + cache runs (Lab), the tables
  plots.py       the figures
checks/
  check_accumulation.py   chunked == full-batch gradient: float64 to 1e-16, end to end to float32 round-off
  check_ssim.py           the GPU SSIM against skimage.metrics.structural_similarity
```

- **Forward model.** After a 1-D inverse FFT along the fully sampled readout x, every x-slice is
  its own 2-D problem: image × coil maps → 2-D FFT → sampled entries. The loss is the MSE
  against the sampled k-space.
- **Training.** Adam, learning rate 1e-2, one step per epoch on the full-batch gradient,
  1000 epochs, seed 35. The networks of one method train one after another.
- **Evaluation.** Every 10 epochs the whole volume is scored against the reference, inside the
  brain: SSIM (7 × 7 window) and PSNR per x-slice and TI. Before scoring, one gain puts the
  reconstruction on the reference's scale, and both are clipped to the reference's 1-99 %
  range. A run is reported at its whole-volume SSIM peak. That peak is chosen with the ground
  truth, which is the reason for notebook 1's near-peak analysis.
- **Reproducibility.** tiny-cuda-nn's hash-grid backward adds into its table with atomics, so
  runs are not bit-reproducible. Two runs of the same seed agree for the first ~20 epochs and
  then drift apart by round-off: a fully 3D peak varies by ~0.002 SSIM between such runs. Compare
  differences between methods with that spread in mind.

## Checks

```bash
python -m checks.check_accumulation    # A: objective in float64, C: auto-chunk arithmetic, B: end to end (needs the phantom)
python -m inr_demo.phantom --check     # physics self-checks of the generated phantom
```

## AI Usage Disclaimer
Anthropic's Claude Code was used in the creation of this repository. 

## References

- **INR for multi-contrast MRI:** N. Niessen, C.M. Pirkl, A.B. Solana, H. Eichhorn, V. Spieker,
  W. Huang, T. Sprenger, M.I. Menzel, J.A. Schnabel, on behalf of the PREDICTOM consortium.
  INR meets multi-contrast MRI reconstruction. *Reconstruction and Imaging Motion Estimation
  (RIME 2025)*, LNCS, pp. 23-33, 2025. [doi:10.1007/978-3-032-06103-4_3](https://doi.org/10.1007/978-3-032-06103-4_3)
- **MPnRAGE:** S. Kecskemeti, A. Samsonov, S.A. Hurley, D.C. Dean, A. Field, A.L. Alexander.
  MPnRAGE: A technique to simultaneously acquire hundreds of differently contrasted MPRAGE images
  with applications to quantitative T1 mapping. *Magn. Reson. Med.* 75(3):1040-1053, 2016.
- **CPD sampling** (the masks in `data/cpd_masks/` were generated with the authors' MATLAB code):
  E. Levine, B. Daniel, S. Vasanawala, B. Hargreaves, M. Saranathan. 3D Cartesian MRI with
  compressed sensing and variable view sharing using complementary Poisson-disc sampling.
  *Magn. Reson. Med.* 77(5):1774-1785, 2017.
- **Hash encoding:** T. Müller, A. Evans, C. Schied, A. Keller. Instant neural graphics primitives
  with a multiresolution hash encoding. *ACM Trans. Graph.* 41(4):102, 2022.
- **BrainWeb** (please cite when you use the phantom): C.A. Cocosco, V. Kollokian, R.K.-S. Kwan,
  A.C. Evans. BrainWeb: Online interface to a 3D MRI simulated brain database. *NeuroImage*
  5(4):S425, 1997. R.K.-S. Kwan, A.C. Evans, G.B. Pike. MRI simulation-based evaluation of
  image-processing and classification methods. *IEEE Trans. Med. Imaging* 18(11):1085-1097, 1999.
  R.K.-S. Kwan, A.C. Evans, G.B. Pike. An extensible MRI simulator for post-processing evaluation.
  *Visualization in Biomedical Computing (VBC'96)*, LNCS 1131:135-140, 1996. D.L. Collins,
  A.P. Zijdenbos, V. Kollokian, J.G. Sled, N.J. Kabani, C.J. Holmes, A.C. Evans. Design and
  construction of a realistic digital brain phantom. *IEEE Trans. Med. Imaging* 17(3):463-468,
  1998. For the 20 anatomical models: B. Aubert-Broche, M. Griffin, G.B. Pike, A.C. Evans,
  D.L. Collins. Twenty new digital brain phantoms for creation of validation image data bases.
  *IEEE Trans. Med. Imaging* 25(11):1410-1416, 2006.
