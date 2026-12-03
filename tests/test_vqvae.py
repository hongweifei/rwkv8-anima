"""分词器的形状与量化检查。"""

from __future__ import annotations

import torch

from anima.vq import VQVAE


def make_vq() -> VQVAE:
    torch.manual_seed(0)
    return VQVAE(downsample=8, base_channels=16, latent_dim=32, codebook_size=64)


def test_output_shapes() -> None:
    model = make_vq()
    images = torch.rand(2, 3, 32, 32) * 2 - 1
    output = model(images)
    assert output["reconstruction"].shape == images.shape
    assert output["codes"].shape == (2, 4, 4)
    assert output["codes"].max() < 64
    assert torch.isfinite(output["loss"])


def test_non_square_input() -> None:
    model = make_vq()
    images = torch.rand(2, 3, 24, 32) * 2 - 1
    output = model(images)
    assert output["reconstruction"].shape == images.shape
    assert output["codes"].shape == (2, 3, 4)


def test_decode_from_codes() -> None:
    model = make_vq()
    codes = torch.randint(0, 64, (3, 16))
    images = model.decode_from_codes(codes)
    assert images.shape == (3, 3, 32, 32)
    assert images.min() >= -1.0 and images.max() <= 1.0


def test_decode_from_codes_grid() -> None:
    model = make_vq()
    codes = torch.randint(0, 64, (2, 12))
    images = model.decode_from_codes(codes, (3, 4))
    assert images.shape == (2, 3, 24, 32)


def test_perplexity_bounds() -> None:
    model = make_vq()
    output = model(torch.rand(4, 3, 32, 32) * 2 - 1)
    perplexity = output["perplexity"].item()
    assert 1.0 <= perplexity <= 64.0
