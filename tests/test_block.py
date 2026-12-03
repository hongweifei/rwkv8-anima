"""RWKV-8 单块的形状与因果性检查。"""

from __future__ import annotations

import torch

from anima.rwkv8.block import RWKV8Block


def make_block(vocab_size: int = 32) -> RWKV8Block:
    torch.manual_seed(0)
    return RWKV8Block(d_model=64, n_head=4, ffn_ratio=2.0, vocab_size=vocab_size)


def test_shapes() -> None:
    block = make_block()
    x = torch.randn(2, 7, 64)
    tokens = torch.randint(0, 32, (2, 7))
    out = block(x, tokens)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_causality() -> None:
    """改动最后一个位置不应影响此前位置的输出。"""
    block = make_block().eval()
    x = torch.randn(1, 6, 64)
    tokens = torch.randint(0, 32, (1, 6))
    baseline = block(x, tokens)

    perturbed_input = x.clone()
    perturbed_input[:, -1] += 1.0
    perturbed = block(perturbed_input, tokens)

    assert torch.allclose(baseline[:, :-1], perturbed[:, :-1], atol=1e-5)


def test_batch_independence() -> None:
    block = make_block().eval()
    x = torch.randn(2, 5, 64)
    tokens = torch.randint(0, 32, (2, 5))
    together = block(x, tokens)
    alone = block(x[:1], tokens[:1])
    assert torch.allclose(together[:1], alone, atol=1e-5)


def test_deepembed_absent() -> None:
    """关闭 DeepEmbed 时不应构造调制表。"""
    block = RWKV8Block(d_model=32, n_head=4, vocab_size=0)
    assert block.deepembed is None
    out = block(torch.randn(1, 4, 32), torch.zeros(1, 4, dtype=torch.long))
    assert out.shape == (1, 4, 32)


def test_chunked_matches_sequential() -> None:
    """分块并行路径与逐时间步递推路径输出一致。"""
    torch.manual_seed(0)
    sequential = RWKV8Block(d_model=64, n_head=4, ffn_ratio=2.0, vocab_size=32, chunk=0).eval()
    x = torch.randn(2, 17, 64)
    tokens = torch.randint(0, 32, (2, 17))
    expected = sequential(x, tokens)

    for chunk in (4, 8, 16):
        block = RWKV8Block(
            d_model=64, n_head=4, ffn_ratio=2.0, vocab_size=32, chunk=chunk
        ).eval()
        block.load_state_dict(sequential.state_dict())
        actual = block(x, tokens)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4), (
            chunk,
            (actual - expected).abs().max().item(),
        )


def test_chunked_causality_across_blocks() -> None:
    """块边界之后的位置不应回看未来。"""
    block = RWKV8Block(d_model=64, n_head=4, vocab_size=32, chunk=4).eval()
    x = torch.randn(1, 11, 64)
    tokens = torch.randint(0, 32, (1, 11))
    baseline = block(x, tokens)
    perturbed_input = x.clone()
    perturbed_input[:, 6] += 1.0
    perturbed = block(perturbed_input, tokens)
    assert torch.allclose(baseline[:, :6], perturbed[:, :6], atol=1e-5)
    assert not torch.allclose(baseline[:, 6:], perturbed[:, 6:], atol=1e-5)

