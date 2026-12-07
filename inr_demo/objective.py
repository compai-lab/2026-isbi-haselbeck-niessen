"""The objective: k-space data consistency plus an optional total-variation (TV) regularizer.

    L(theta) = || M F C x_theta - y ||^2 / N_grid  +  w * TV(|x_theta|)

x_theta (B, TI, Vy, Vz) is the network's image of B x-slices, C the coil maps, F the centred 2-D
FFT, M the sampling mask, y the sampled hybrid k-space.

Gradient accumulation (slice chunks) and why it is exact
-------------------------------------------------------
Both terms are MEANS. The data term averages over (B, TI, coil, Vy, Vz), and every slice holds
the same number of entries, so for chunks c of C_c slices

    L_full = sum_c (C_c / B) * L_c

and backpropagating w_c * L_c chunk by chunk accumulates exactly the full-batch gradient. The
2-D TV is a mean over (B, TI, Vy-1, Vz-1): separable the same way.

A 3-D TV couples neighbouring slices through its x difference, which breaks this twice: per-chunk
evaluation drops the differences across chunk seams, and its mean runs over B-1 slice PAIRS. Both
are recovered by evaluating it on the chunk extended by ONE LEADING SLICE (the halo):

    chunk c > 0 sees x[c0-1 : c1] -> terms c0-1 .. c1-2     chunk 0 sees x[0 : c1] -> terms 0 .. c1-2

so every pair term appears exactly once, and `_chunk_scale` turns each chunk's own mean into its
share of the volume's mean, pre-divided by w_c. The halo slice is forwarded again rather than
cached: the previous chunk's graph is already freed, and a cached copy would carry no gradient.
"""
import torch
import torch.nn.functional as F

from .data import fft2c


def kspace_mse(img, kdata, csm, obs, obs_fraction):
    """Data consistency of the images (B, TI, Vy, Vz) with the sampled k-space (B, N_obs).

    Only the sampled entries are compared; scaling the mean by obs_fraction = N_obs / N_grid gives
    the value of the plain MSE over the whole zero-filled (TI, coil, Vy, Vz) grid."""
    coil_k = fft2c(img.unsqueeze(2) * csm.unsqueeze(1))                 # (B, TI, coil, Vy, Vz)
    pred = coil_k.reshape(coil_k.shape[0], -1).index_select(1, obs)
    return F.mse_loss(torch.view_as_real(pred), torch.view_as_real(kdata)) * obs_fraction


def tv2d(x, chunk=None):
    """In-plane TV of every slice and TI, mean over (B, TI, Vy-1, Vz-1). Slice-separable."""
    x = x.abs()
    dy = (x[:, :, :, 1:] - x[:, :, :, :-1])[:, :, :-1, :]
    dz = (x[:, :, 1:, :] - x[:, :, :-1, :])[:, :, :, :-1]
    return (dy.pow(2) + dz.pow(2) + 1e-8).sqrt().mean()


def _halo_scale(chunk, n_in, boundary_term):
    """Factor on a chunk's own mean so that sum_c w_c * L_c is the full-volume mean.
    chunk = (c0, c1, B) or None (the input is the whole slice extent)."""
    if chunk is None:
        return 1.0
    c0, c1, total = chunk
    expected = c1 - c0 + (c0 > 0)
    if n_in != expected:
        raise ValueError(f"chunk [{c0},{c1}) of {total} needs {expected} slices (chunk + halo), got {n_in}")
    if boundary_term:                       # B terms in all: n_in - 1 pairs, + the last slice's own
        return (n_in - 1 + (c1 == total)) / (c1 - c0)
    return ((n_in - 1) * total) / ((c1 - c0) * (total - 1))     # B - 1 pair terms in all


def tv3d(x, chunk=None):
    """Isotropic 3-D TV, sqrt(dx^2 + dy^2 + dz^2), one term per slice PAIR: mean over
    (B-1, TI, Vy-1, Vz-1). The input's last slice gets no term of its own."""
    assert x.shape[0] > 1, "3-D TV needs at least 2 slices"
    x = x.abs()
    dx = (x[1:] - x[:-1])[:, :, :-1, :-1]
    dy = (x[:, :, :, 1:] - x[:, :, :, :-1])[:-1, :, :-1, :]
    dz = (x[:, :, 1:, :] - x[:, :, :-1, :])[:-1, :, :, :-1]
    return (dx.pow(2) + dy.pow(2) + dz.pow(2) + 1e-8).sqrt().mean() * _halo_scale(chunk, x.shape[0], False)


def tv3d_neumann(x, chunk=None):
    """3-D TV with dx = 0 past the last slice (a Neumann boundary): that slice keeps its in-plane
    term, and the mean runs over B slice terms. For block-wise fits: plain tv3d would leave the
    last slice of every block (15, 31, ...) without in-plane TV."""
    assert x.shape[0] > 1, "3-D TV needs at least 2 slices"
    x = x.abs()
    owns_last = chunk is None or chunk[1] == chunk[2]
    dx = (x[1:] - x[:-1])[:, :, :-1, :-1]
    dy = (x[:, :, :, 1:] - x[:, :, :, :-1])[:, :, :-1, :]
    dz = (x[:, :, 1:, :] - x[:, :, :-1, :])[:, :, :, :-1]
    if owns_last:
        dx = torch.cat([dx, torch.zeros_like(dx[:1])])
    else:                                    # the chunk's last slice is the next chunk's halo
        dy, dz = dy[:-1], dz[:-1]
    return (dx.pow(2) + dy.pow(2) + dz.pow(2) + 1e-8).sqrt().mean() * _halo_scale(chunk, x.shape[0], True)


# name -> (function, needs a halo slice when chunked)
REGULARIZERS = {'tv2d': (tv2d, False), 'tv3d': (tv3d, True), 'tv3d_neumann': (tv3d_neumann, True)}
