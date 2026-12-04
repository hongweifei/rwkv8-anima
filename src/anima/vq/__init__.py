"""矢量量化自编码器。"""

from .perceptual import PerceptualLoss
from .vqvae import VQVAE, VectorQuantizer

__all__ = ["PerceptualLoss", "VQVAE", "VectorQuantizer"]
