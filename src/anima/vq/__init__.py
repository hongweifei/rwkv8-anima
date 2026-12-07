"""矢量量化自编码器。"""

from .rvqvae import RVQVAE, VectorQuantizer, load_weights

__all__ = ["RVQVAE", "VectorQuantizer", "load_weights"]
