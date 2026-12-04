"""分块并行 WKV-7 与逐时间步递推的数值一致性校验。"""

from __future__ import annotations

import pytest
import torch

from anima.rwkv8.wkv7_chunked import chunked_wkv


def sequential_wkv(r, k, c, v, w):
    """逐时间步参考实现，与 RWKV8Block.time_mixing 内的递推逐项一致。"""
    batch, heads, steps, width = r.shape
    state = r.new_zeros(batch, heads, width, width)
    outputs = []
    for t in range(steps):
        state = state * w[:, :, t].unsqueeze(-1)
        state = state - (state @ k[:, :, t].unsqueeze(-1)) * c[:, :, t].unsqueeze(-2)
        state = state + v[:, :, t].unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
        outputs.append((state @ r[:, :, t].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs, dim=2), state


def make_inputs(batch=3, heads=2, steps=20, width=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, heads, steps, width)
    r = torch.randn(shape, generator=gen)
    k = torch.nn.functional.normalize(torch.randn(shape, generator=gen), dim=-1)
    c = k * torch.rand(shape, generator=gen)
    v = torch.randn(shape, generator=gen)
    # 与模型初始化一致：w = exp(-sigmoid(...)/sqrt(e))，取值落在 (0.545, 1)
    w = torch.exp(-torch.rand(shape, generator=gen) / torch.e / 1.0 - 0.05)
    w = w.clamp(0.545, 1.0)
    return r, k, c, v, w


@pytest.mark.parametrize("chunk", [4, 8, 16, 32, 48])
@pytest.mark.parametrize("steps", [1, 7, 16, 20])
def test_matches_sequential(chunk: int, steps: int) -> None:
    r, k, c, v, w = make_inputs(steps=steps)
    expected, expected_state = sequential_wkv(r, k, c, v, w)
    actual, actual_state = chunked_wkv(r, k, c, v, w, chunk=chunk, log_decay_floor=None)
    assert torch.allclose(actual, expected, atol=2e-4, rtol=2e-3), (
        (actual - expected).abs().max().item()
    )
    assert torch.allclose(actual_state, expected_state, atol=2e-4, rtol=2e-3)


def test_state_carries_across_calls() -> None:
    """分两段前向等价于一次完整前向，验证块间状态传递。"""
    r, k, c, v, w = make_inputs(steps=24, seed=7)
    expected, expected_state = sequential_wkv(r, k, c, v, w)

    head_out, head_state = chunked_wkv(
        r[:, :, :11], k[:, :, :11], c[:, :, :11], v[:, :, :11], w[:, :, :11],
        chunk=4, log_decay_floor=None,
    )
    tail_out, tail_state = chunked_wkv(
        r[:, :, 11:], k[:, :, 11:], c[:, :, 11:], v[:, :, 11:], w[:, :, 11:],
        state=head_state, chunk=4, log_decay_floor=None,
    )
    actual = torch.cat([head_out, tail_out], dim=2)
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-4)
    assert torch.allclose(tail_state, expected_state, atol=2e-5, rtol=2e-4)


def test_dtype_preserved() -> None:
    r, k, c, v, w = make_inputs(steps=8)
    out, _ = chunked_wkv(
        r.to(torch.bfloat16), k.to(torch.bfloat16), c.to(torch.bfloat16),
        v.to(torch.bfloat16), w.to(torch.bfloat16), chunk=4,
    )
    assert out.dtype is torch.bfloat16


def test_long_decay_chain_is_stable() -> None:
    """衰减取到最坏情况并拉长序列，检查不产生 NaN。"""
    r, k, c, v, w = make_inputs(steps=64)
    w = torch.full_like(w, 0.545)
    out, state = chunked_wkv(r, k, c, v, w, chunk=8)
    assert torch.isfinite(out).all()
    assert torch.isfinite(state).all()


@pytest.mark.parametrize("chunk", [16, 32, 48])
def test_worst_case_decay_matches_sequential(chunk: int) -> None:
    """全部通道取衰减下界时，分块结果仍与逐时间步一致。"""
    r, k, c, v, w = make_inputs(steps=96, seed=3)
    w = torch.full_like(w, 0.545)
    expected, _ = sequential_wkv(r, k, c, v, w)
    actual, _ = chunked_wkv(r, k, c, v, w, chunk=chunk, log_decay_floor=None)
    relative = (actual - expected).abs().max().item() / expected.abs().max().item()
    assert relative < 1e-3, relative


def test_decay_floor_bounds_amplification() -> None:
    """衰减取到下界时，截断把块内放大倍数限制住，输出与梯度都保持有限。"""
    r, k, c, v, w = make_inputs(steps=96, seed=5)
    w = torch.full_like(w, 0.545)
    for tensor in (r, k, c, v, w):
        tensor.requires_grad_(True)
    out, state = chunked_wkv(r, k, c, v, w, chunk=48)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert out.abs().max() < 1e3
    (out.sum() + state.sum()).backward()
    for tensor in (r, k, c, v, w):
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().max() < 1e6
