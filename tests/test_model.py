"""序列布局与自回归模型接口检查。"""

from __future__ import annotations

import pytest
import torch

from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout


def make_model(n_image: int = 16, n_tag: int = 8) -> AnimaLM:
    torch.manual_seed(0)
    layout = TokenLayout(n_image=n_image, n_tag=n_tag)
    return AnimaLM(AnimaConfig(layout=layout, d_model=32, n_layer=2, n_head=4, ffn_ratio=2.0))


def test_layout_ids() -> None:
    layout = TokenLayout(n_image=16, n_tag=8)
    assert layout.bos == 16
    assert layout.sep == 17
    assert layout.eos == 18
    assert layout.pad == 19
    assert layout.img_start == 20
    assert layout.img_end == 21
    assert layout.grid_id(0) == 22
    assert layout.grid_id(3) == 25
    assert layout.level_id(0) == 26
    assert layout.level_id(2) == 28
    assert layout.tag_id(0) == 29
    assert layout.vocab_size == 37


def test_layout_single_stage() -> None:
    layout = TokenLayout(n_image=16, n_tag=8, n_stage=1)
    assert layout.level_id(0) == 26
    assert layout.tag_id(0) == 27
    assert layout.vocab_size == 35
    with pytest.raises(IndexError):
        layout.level_id(1)


def test_forward_and_loss() -> None:
    model = make_model()
    layout = model.cfg.layout
    sequence = torch.tensor([[layout.bos, layout.tag_id(1), layout.sep, 3, 4, 5, layout.eos]])
    # 目标与输入错一位，前缀部分不计损失
    targets = torch.tensor([[-100, -100, -100, 4, 5, layout.eos]])
    logits, loss = model(sequence[:, :-1], targets)
    assert logits.shape == (1, 6, layout.vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_loss_mask_ignores_prefix() -> None:
    model = make_model()
    layout = model.cfg.layout
    sequence = torch.tensor([[layout.bos, layout.tag_id(1), layout.sep, 3, 4, 5, layout.eos]])
    targets = torch.tensor([[-100, -100, -100, 4, 5, layout.eos]])
    mask = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    _, masked_loss = model(sequence[:, :-1], targets, mask)
    _, full_loss = model(sequence[:, :-1], targets)
    assert masked_loss.item() == full_loss.item()

    dropped = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]])
    _, partial_loss = model(sequence[:, :-1], targets, dropped)
    assert partial_loss.item() != full_loss.item()


def test_generate_prefix() -> None:
    model = make_model()
    layout = model.cfg.layout
    prefix = torch.tensor([[layout.bos, layout.tag_id(0), layout.sep, layout.img_start, layout.grid_id(0)]])
    generator = torch.Generator().manual_seed(0)
    codes = model.generate(
        prefix, 8, temperature=1.0, top_k=4, generator=generator,
        stop_tokens={layout.img_end, layout.eos},
        allowed_tokens=set(range(layout.n_image)),
    )
    assert len(codes) <= 8
    assert all(layout.is_code(code) for code in codes)


def test_deepembed_is_identity_at_init() -> None:
    model = make_model()
    for block in model.blocks:
        assert block.deepembed is not None
        assert torch.all(block.deepembed.weight == 1.0)


def test_deepembed_modulates_ffn_output() -> None:
    model = make_model()
    model.eval()
    idx = torch.tensor([[model.cfg.layout.bos, 3, 4, 5]])
    with torch.no_grad():
        base = model(idx)
        for block in model.blocks:
            block.deepembed.weight.fill_(2.0)
        scaled = model(idx)
    assert not torch.allclose(base, scaled)


def make_rosa_model() -> AnimaLM:
    torch.manual_seed(0)
    layout = TokenLayout(n_image=16, n_tag=8)
    config = AnimaConfig(layout=layout, d_model=32, n_layer=1, n_head=4, ffn_ratio=2.0, rosa=True)
    return AnimaLM(config)


def test_rosa_starts_at_zero_and_carries_gradient() -> None:
    model = make_rosa_model()
    assert model.rosa_emb is not None
    assert torch.all(model.rosa_emb.emb.weight == 0.0)
    assert model.rosa_emb.emb.weight.requires_grad


def test_rosa_feature_changes_output() -> None:
    model = make_rosa_model()
    model.eval()
    # 序列含重复片段，ROSA 才有非空预测；各通道取不同数值，避免被 LayerNorm 的均值消去
    idx = torch.tensor([[3, 4, 3, 4, 5]])
    with torch.no_grad():
        base = model(idx)
        model.rosa_emb.emb.weight.normal_(std=0.5)
        changed = model(idx)
    assert not torch.allclose(base, changed, atol=1e-5)


def test_generate_with_rosa() -> None:
    model = make_rosa_model()
    layout = model.cfg.layout
    prefix = torch.tensor([[layout.bos, layout.tag_id(0), layout.sep, layout.img_start, layout.grid_id(0)]])
    generator = torch.Generator().manual_seed(0)
    codes = model.generate(
        prefix, 6, temperature=1.0, top_k=4, generator=generator,
        stop_tokens={layout.img_end, layout.eos},
        allowed_tokens=set(range(layout.n_image)),
    )
    assert len(codes) <= 6
    assert all(layout.is_code(code) for code in codes)
