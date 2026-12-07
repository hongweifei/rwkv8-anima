"""EmbedAttention 的因果性、缓存规模与按层接入检查。"""

from __future__ import annotations

import torch

from anima.rwkv8.embed_attn import EmbedAttention
from anima.rwkv8.model import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout


def make_dea(vocab_size: int = 32, d_model: int = 64) -> EmbedAttention:
    torch.manual_seed(0)
    return EmbedAttention(d_model, vocab_size, head_dim=32, kv_dim=8).eval()


def test_output_shape() -> None:
    embed_attn = make_dea()
    x = torch.randn(2, 7, 64)
    tokens = torch.randint(0, 32, (2, 7))
    assert embed_attn(x, tokens).shape == (2, 7, 64)


def test_causality() -> None:
    """改动后段 token，前段的输出保持不变。"""
    embed_attn = make_dea()
    x = torch.randn(1, 9, 64)
    tokens = torch.randint(0, 32, (1, 9))
    with torch.no_grad():
        base = embed_attn(x, tokens)
        altered = tokens.clone()
        altered[0, 6:] = (altered[0, 6:] + 1) % 32
        changed_x = x.clone()
        changed_x[0, 6:] = torch.randn(3, 64)
        after = embed_attn(changed_x, altered)
    assert torch.allclose(base[:, :6], after[:, :6], atol=1e-5)


def test_kv_cache_size() -> None:
    """缓存的只有 k_low 与 v_low，合计每 token 2 * kv_dim 个值。"""
    embed_attn = make_dea()
    x = torch.randn(2, 5, 64)
    tokens = torch.randint(0, 32, (2, 5))
    with torch.no_grad():
        _, k, v, (k_low, v_low) = embed_attn.project(x, tokens)
    assert k_low.shape[-1] == embed_attn.kv_dim
    assert v_low.shape[-1] == embed_attn.kv_dim
    assert k.shape[-1] == embed_attn.head_dim
    assert v.shape[-1] == 64


def test_token_embedding_modulates_key() -> None:
    embed_attn = make_dea()
    x = torch.randn(1, 4, 64)
    tokens = torch.randint(0, 32, (1, 4))
    with torch.no_grad():
        _, base, _, _ = embed_attn.project(x, tokens)
        embed_attn.k_emb.weight.normal_(std=0.5)
        _, changed, _, _ = embed_attn.project(x, tokens)
    assert not torch.allclose(base, changed)


def test_enabled_per_layer() -> None:
    layout = TokenLayout(n_image=16, n_tag=8)
    model = AnimaLM(
        AnimaConfig(layout=layout, d_model=32, n_layer=3, n_head=4, ffn_ratio=2.0, embed_attn_layers=(0, 2))
    )
    assert [block.embed_attn is not None for block in model.blocks] == [True, False, True]


def test_forward_and_loss_with_dea() -> None:
    torch.manual_seed(0)
    layout = TokenLayout(n_image=16, n_tag=8)
    model = AnimaLM(
        AnimaConfig(layout=layout, d_model=32, n_layer=2, n_head=4, ffn_ratio=2.0, embed_attn_layers=(0,))
    )
    sequence = torch.tensor([[layout.bos, layout.tag_id(1), layout.sep, 3, 4, 5, layout.eos]])
    targets = torch.tensor([[-100, -100, -100, 4, 5, layout.n_image]])
    _, loss = model(sequence[:, :-1], targets)
    assert torch.isfinite(loss)
