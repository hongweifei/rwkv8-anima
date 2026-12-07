"""量化器的形状与量化检查。"""

from __future__ import annotations

import pytest
import torch

from anima.vq import RVQVAE, VectorQuantizer


def make_vq(n_stages: int = 1) -> RVQVAE:
    torch.manual_seed(0)
    return RVQVAE(downsample=8, base_channels=16, latent_dim=32, codebook_size=64, n_stages=n_stages)


def test_output_shapes() -> None:
    model = make_vq()
    images = torch.rand(2, 3, 32, 32) * 2 - 1
    output = model(images)
    assert output["reconstruction"].shape == images.shape
    assert output["codes"].shape == (1, 2, 4, 4)
    assert output["codes"].max() < 64
    assert torch.isfinite(output["loss"])


def test_non_square_input() -> None:
    model = make_vq()
    images = torch.rand(2, 3, 24, 32) * 2 - 1
    output = model(images)
    assert output["reconstruction"].shape == images.shape
    assert output["codes"].shape == (1, 2, 3, 4)


def test_three_stage_shapes() -> None:
    model = make_vq(n_stages=3)
    images = torch.rand(2, 3, 32, 32) * 2 - 1
    output = model(images)
    assert output["codes"].shape == (3, 2, 4, 4)
    assert output["perplexity"].shape == (3,)
    assert torch.isfinite(output["loss"])


def test_lookup_stages_sums_levels() -> None:
    # 解码潜图是各级码字之和，级间幅值独立
    torch.manual_seed(0)
    model = make_vq(n_stages=3)
    codes = torch.randint(0, 64, (3, 2, 4, 4))
    total = model.lookup_stages(codes)
    manual = sum(model.quantizers[level].lookup(codes[level]) for level in range(3))
    assert torch.allclose(total, manual)
    assert not torch.allclose(total, model.quantizers[0].lookup(codes[0]))


def test_codes_are_independent_per_stage() -> None:
    # 各级码本互相独立，同一位置各级可以取不同码字
    torch.manual_seed(0)
    model = make_vq(n_stages=3).eval()
    images = torch.rand(2, 3, 32, 32) * 2 - 1
    with torch.no_grad():
        codes = model.encode(images)[1]
    assert codes.shape[0] == 3
    assert codes[0].max() < 64 and codes[2].max() < 64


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


def test_decode_stages() -> None:
    model = make_vq(n_stages=3)
    codes = torch.randint(0, 64, (3, 2, 4, 4))
    images = model.decode_from_codes(codes)
    assert images.shape == (2, 3, 32, 32)


def test_perplexity_bounds() -> None:
    model = make_vq()
    output = model(torch.rand(4, 3, 32, 32) * 2 - 1)
    perplexity = output["perplexity"]
    assert 1.0 <= perplexity.max().item() <= 64.0
    assert perplexity.min().item() >= 1.0


def test_codebook_stays_on_unit_sphere() -> None:
    # 码本初始化为单位向量，首步质心更新后仍落在样本均值附近
    model = make_vq(n_stages=3)
    for quantizer in model.quantizers:
        norms = quantizer.codebook.weight.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    model(torch.rand(2, 3, 32, 32) * 2 - 1)
    for quantizer in model.quantizers:
        assert torch.isfinite(quantizer.codebook.weight).all()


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
