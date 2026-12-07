"""Implicit neural representations for multi-contrast 3-D MRI: slice-wise, block-wise and fully 3D
networks on a BrainWeb MPnRAGE phantom, with exact gradient accumulation and TV regularization."""
import os

# Must be set before torch first touches the GPU. A 3-D TV's halo slices otherwise make the
# caching allocator reserve ~2x the memory it hands out on a fully 3D fit.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from .data import load_volume                      # noqa: E402
from .recon import METHODS, Reconstructor, reconstruct   # noqa: E402
from .experiment import Lab, REGS                  # noqa: E402

__all__ = ['load_volume', 'METHODS', 'Reconstructor', 'reconstruct', 'Lab', 'REGS']
