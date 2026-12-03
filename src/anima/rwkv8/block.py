"""主干单块：RWKV-7 时间混合 + 通道混合，带 RWKV-8 的 DeepEmbed。

时序混合沿用 RWKV-7 的广义 delta 规则递推，公式与官方 numpy 参考实现
（RWKV-LM/rwkv_v7/rwkv_v7_numpy.py）逐项对应。

RWKV-8（Heron）公布的特性包括 DeepEmbed、DeepEmbedAttention 与 ROSA 三项，都是在
RWKV-7 结构上叠加的机制。本模块实现 DeepEmbed：每层 FFN 按输入 token 索引取一个
可学习向量，乘到该层 FFN 输出上，即 ``out * deepemb(idx)``。向量按 1 初始化，训练
起点等价于不加调制，随训练学习各自的缩放。DeepEmbedAttention 与 ROSA 未实现。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .dea import DeepEmbedAttention
from .wkv7_chunked import chunked_wkv

LN_EPS = 1e-5
# 官方 group_norm 使用 64e-5，此处保持一致
GN_EPS = 6.4e-4


def _lerp(x: torch.Tensor, x_prev: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """RWKV 的 token shift：当前步与上一时间步的线性插值。"""
    return x + mix * (x_prev - x)


def _shift_prev(x: torch.Tensor) -> torch.Tensor:
    """取上一时间步的输入，首步以自身填充以保持形状。"""
    return torch.cat([x[:, :1], x[:, :-1]], dim=1)


class RWKV8Block(nn.Module):
    """时间混合（WKV-7 分块并行）+ 通道混合（带 DeepEmbed 调制）。

    chunk 为分块并行的时间块长，设为 0 时退回逐时间步递推（仅用于数值对照）。
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        ffn_ratio: float = 4.0,
        vocab_size: int = 0,
        chunk: int = 16,
        dea_vocab: int = 0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model={d_model} 无法被 n_head={n_head} 整除")
        self.chunk = chunk
        self.d_model = d_model
        self.n_head = n_head
        self.head_size = d_model // n_head
        rank = max(16, d_model // 8)

        # 六路 token shift 系数：r, w, k, v, a, g
        self.mix = nn.Parameter(torch.zeros(6))
        self.mix_ffn = nn.Parameter(torch.zeros(1))

        self.Wr = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

        self.Ww1 = nn.Linear(d_model, rank, bias=False)
        self.Ww2 = nn.Linear(rank, d_model, bias=False)
        # 初始衰减约为每步 0.95，对应约 20 步的半衰期，适配 64 token 的图像序列
        self.w_bias = nn.Parameter(torch.full((d_model,), -2.4))

        self.Wa1 = nn.Linear(d_model, rank, bias=False)
        self.Wa2 = nn.Linear(rank, d_model, bias=False)
        self.a_bias = nn.Parameter(torch.zeros(d_model))

        self.Wg1 = nn.Linear(d_model, d_model, bias=False)
        self.Wg2 = nn.Linear(d_model, d_model, bias=False)

        self.k_k = nn.Parameter(torch.ones(d_model))
        self.k_a = nn.Parameter(torch.ones(d_model))
        self.r_k = nn.Parameter(torch.ones(self.head_size))
        self.ln_w = nn.Parameter(torch.ones(d_model))
        self.ln_b = nn.Parameter(torch.zeros(d_model))

        self.ln1 = nn.LayerNorm(d_model, eps=LN_EPS)
        self.ln2 = nn.LayerNorm(d_model, eps=LN_EPS)

        hidden = int(d_model * ffn_ratio)
        self.Wk_f = nn.Linear(d_model, hidden, bias=False)
        self.Wv_f = nn.Linear(hidden, d_model, bias=False)

        # DeepEmbed：每个 token 一个逐通道缩放向量，按 1 初始化使训练起点为恒等调制
        self.deepembed = nn.Embedding(vocab_size, d_model) if vocab_size > 0 else None
        if self.deepembed is not None:
            nn.init.ones_(self.deepembed.weight)

        # DEA：按层选择性启用的因果注意力，键值经 32 维低秩投影与 token 嵌入重建
        self.dea = DeepEmbedAttention(d_model, dea_vocab) if dea_vocab > 0 else None

    def time_mixing(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = x.shape
        heads, head_size = self.n_head, self.head_size
        prev = _shift_prev(x)

        mr, mw, mk, mv, ma, mg = self.mix.unbind()
        r = self.Wr(_lerp(x, prev, mr))
        k = self.Wk(_lerp(x, prev, mk))
        v = self.Wv(_lerp(x, prev, mv))
        xw = _lerp(x, prev, mw)
        xa = _lerp(x, prev, ma)
        xg = _lerp(x, prev, mg)

        w = torch.exp(-torch.sigmoid(self.Ww2(torch.tanh(self.Ww1(xw))) + self.w_bias) / math.sqrt(math.e))
        a = torch.sigmoid(self.Wa2(self.Wa1(xa)) + self.a_bias)
        g = self.Wg2(torch.sigmoid(self.Wg1(xg)))

        # 官方顺序：先用原始 k 生成 kk，再用 a 修正 k
        kk = k * self.k_k
        k = k + k * (a - 1.0) * self.k_a

        r = r.view(batch, steps, heads, head_size)
        k = k.view(batch, steps, heads, head_size)
        kk = kk.view(batch, steps, heads, head_size)
        v = v.view(batch, steps, heads, head_size)
        w = w.view(batch, steps, heads, head_size)
        a = a.view(batch, steps, heads, head_size)

        # 键向量按 head 做 L2 归一化，分块与串行共用同一份输入
        kk = kk / torch.clamp(kk.norm(dim=-1, keepdim=True), min=1e-12)
        write_dir = kk * a

        if self.chunk > 0:
            y, _ = chunked_wkv(
                r.transpose(1, 2),
                kk.transpose(1, 2),
                write_dir.transpose(1, 2),
                v.transpose(1, 2),
                w.transpose(1, 2),
                k_write=k.transpose(1, 2),
                chunk=self.chunk,
            )
            y = y.transpose(1, 2)
        else:
            state = x.new_zeros(batch, heads, head_size, head_size)
            outputs = []
            for t in range(steps):
                state = state * w[:, t].unsqueeze(-1)
                state = state - (state @ kk[:, t].unsqueeze(-1)) * write_dir[:, t].unsqueeze(-2)
                state = state + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
                outputs.append((state @ r[:, t].unsqueeze(-1)).squeeze(-1))
            y = torch.stack(outputs, dim=1)

        y = (y - y.mean(dim=-1, keepdim=True)) / torch.sqrt(y.var(dim=-1, keepdim=True, unbiased=False) + GN_EPS)
        y = y.reshape(batch, steps, self.d_model) * self.ln_w + self.ln_b

        bonus = (r * k * self.r_k).sum(dim=-1, keepdim=True) * v
        y = y + bonus.reshape(batch, steps, self.d_model)
        return self.Wo(y * g)

    def channel_mixing(self, x: torch.Tensor, tokens: torch.Tensor | None) -> torch.Tensor:
        h = self.ln2(x)
        h = _lerp(h, _shift_prev(h), self.mix_ffn)
        hidden = torch.relu(self.Wk_f(h)) ** 2
        out = self.Wv_f(hidden)
        if self.deepembed is not None and tokens is not None:
            out = out * self.deepembed(tokens)
        return out

    def forward(self, x: torch.Tensor, tokens: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.ln1(x)
        x = x + self.time_mixing(hidden)
        if self.dea is not None and tokens is not None:
            x = x + self.dea(hidden, tokens)
        x = x + self.channel_mixing(x, tokens)
        return x
