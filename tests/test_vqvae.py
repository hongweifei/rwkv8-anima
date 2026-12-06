"""分词器的形状与量化检查。"""

from __future__ import annotations

import pytest
import torch

from anima.vq import VQVAE, VectorQuantizer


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


def test_codebook_stays_on_unit_sphere() -> None:
    model = make_vq()
    model.train()
    model(torch.rand(2, 3, 32, 32) * 2 - 1)
    norms = model.quantizer.codebook.weight.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_usage_tracks_batch() -> None:
    # 衰减取 0 时使用率等于本批分布，便于核对总量与峰值
    torch.manual_seed(0)
    quantizer = VectorQuantizer(64, 32, usage_decay=0.0)
    quantizer.train()
    z = torch.randn(2, 32, 4, 4)
    quantizer(z)
    assert quantizer.usage.sum().item() == pytest.approx(1.0, rel=1e-4)
    assert quantizer.usage.max().item() > 0.0
    assert torch.isfinite(quantizer.codebook.weight).all()


def test_dead_codes_restart() -> None:
    # 阈值远高于均匀份额时所有码字都判为死码，会被重置并清零使用率
    torch.manual_seed(0)
    quantizer = VectorQuantizer(64, 32, restart_threshold=1000.0, usage_decay=0.0)
    quantizer.train()
    quantizer(torch.randn(2, 32, 4, 4))
    assert quantizer.usage.min().item() == 0.0
    assert torch.isfinite(quantizer.codebook.weight).all()
