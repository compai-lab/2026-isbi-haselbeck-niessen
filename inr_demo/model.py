"""The implicit neural representation: a multiresolution hash grid (tiny-cuda-nn) and a small MLP.

A coordinate in [-1, 1)^d (d = 2 for one x-slice, 3 for a block of slices or the whole volume)
goes in; the complex image value of every TI comes out (2 x n_TI real outputs). Nothing is
learned from a training set: one network is fitted, per scan, to that scan's k-space.
"""
import math

import torch
import torch.nn as nn

try:
    import tinycudann as tcnn
except (ImportError, OSError) as exc:            # no GPU visible, or tcnn not built for it
    tcnn = None
    _TCNN_ERROR = exc


def per_level_scale(base_resolution: int, finest: int, n_levels: int) -> float:
    """Growth factor between hash-grid levels that puts `finest` vertices across the finest
    level: one vertex per voxel along the longest axis of the grid being fitted."""
    return math.exp((math.log(finest) - math.log(base_resolution)) / (n_levels - 1))


class INR(nn.Module):
    """Hash-grid encoding + MLP (ReLU), complex output per TI.

    in_dim             2 (one slice) or 3 (a block of slices / the whole volume)
    log2_hashmap_size  entries per level, 2^n: the network's capacity
    hidden             MLP widths, e.g. (64, 64)
    finest             vertices across the finest level (default: the longest axis, 160)
    """

    def __init__(self, in_dim: int, n_ti: int, log2_hashmap_size: int, hidden=(64, 64),
                 n_levels: int = 16, n_features_per_level: int = 2, base_resolution: int = 16,
                 finest: int = 160):
        super().__init__()
        if tcnn is None:
            raise RuntimeError(f"tinycudann could not be imported ({_TCNN_ERROR}); it needs a GPU "
                               f"of an architecture it was built for (see README, Install)")
        self.in_dim, self.n_ti = int(in_dim), int(n_ti)
        self.encoding_config = {
            'otype': 'Grid', 'type': 'Hash', 'n_levels': n_levels,
            'n_features_per_level': n_features_per_level,
            'log2_hashmap_size': int(log2_hashmap_size), 'base_resolution': base_resolution,
            'per_level_scale': per_level_scale(base_resolution, finest, n_levels),
            'interpolation': 'Linear',
        }
        self.encoding = tcnn.Encoding(self.in_dim, self.encoding_config, dtype=torch.float32)
        layers, width = [], self.encoding.n_output_dims
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(inplace=True)]
            width = h
        layers.append(nn.Linear(width, 2 * self.n_ti))
        self.mlp = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """coords (..., in_dim) in [-1, 1) -> complex (..., n_ti)."""
        lead = coords.shape[:-1]
        feats = self.encoding((coords.reshape(-1, self.in_dim) + 1) / 2)
        out = self.mlp(feats)
        return torch.view_as_complex(out.reshape(-1, self.n_ti, 2)).reshape(*lead, self.n_ti)


def coordinate_grid(n_slices: int, vy: int, vz: int, device=None) -> torch.Tensor:
    """(n_slices, Vy, Vz, d) coordinates in [-1, 1): d = 2 for one slice, else 3 (x first).
    Every axis is mapped onto [-1, 1) on its own, half-open so that no two voxels share one."""
    ax = lambda n: torch.linspace(-1, 1, n + 1, device=device)[:-1]
    if n_slices == 1:
        return torch.stack(torch.meshgrid(ax(vy), ax(vz), indexing='ij'), -1).unsqueeze(0)
    return torch.stack(torch.meshgrid(ax(n_slices), ax(vy), ax(vz), indexing='ij'), -1)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
