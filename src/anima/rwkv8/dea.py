"""DeepEmbedAttention（DEA）：带 KV 缓存的单头注意力。

结构按 RWKV-8 系列公开定义实现：

    q     = ln_q(W_q x)                              D → 256
    k_low = W_k x                                    D → 32
    k     = ln_k(k_up(k_low) * k_emb(idx))           32 → 256，再乘按 token 索引的嵌入
    v_low = W_v x                                    D → 32
    v     = ln_v(tanh(v_up(v_low)) * v_emb(idx))     32 → D，再乘按 token 索引的嵌入

32 维低秩投影省的是投影矩阵的参数，不省缓存。

缓存保存完整的键与值：键 256 维、值 D 维，每 token 每层 1024 个值。按 token 索引的
嵌入不进入缓存，推理时按当前 token 现场查表重建。12 层、4096 token、fp32 下约 200 MB，
16384 token 下约 805 MB。

注意力为标准因果缩放点积，输出的线性投影加回主干的残差流。计算量与序列长度平方成
正比；主干按全层启用，不设滑动窗口。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

LN_EPS = 1e-5


@dataclass
class DEACache:
    """逐层注意力缓存的定长缓冲，长度由生成时的序列上界决定。"""

    k: torch.Tensor
    v: torch.Tensor
    length: int = 0


class DeepEmbedAttention(nn.Module):
    """单头 DEA，键值经 32 维低秩投影与 token 嵌入重建。"""

    def __init__(self, d_model: int, vocab_size: int, head_dim: int = 256, kv_dim: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_dim = head_dim
        self.kv_dim = kv_dim

        self.q = nn.Linear(d_model, head_dim, bias=False)
        self.k = nn.Linear(d_model, kv_dim, bias=False)
        self.k_up = nn.Linear(kv_dim, head_dim, bias=False)
        self.v = nn.Linear(d_model, kv_dim, bias=False)
        self.v_up = nn.Linear(kv_dim, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.ln_q = nn.LayerNorm(head_dim, eps=LN_EPS)
        self.ln_k = nn.LayerNorm(head_dim, eps=LN_EPS)
        self.ln_v = nn.LayerNorm(d_model, eps=LN_EPS)

        # 按 token 索引的调制向量，按 1 初始化，使接入时等价于低秩注意力的起点
        self.k_emb = nn.Embedding(vocab_size, head_dim)
        self.v_emb = nn.Embedding(vocab_size, d_model)
        nn.init.ones_(self.k_emb.weight)
        nn.init.ones_(self.v_emb.weight)

    def project(self, x: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (q, k, v, (k_low, v_low))，后两项即需要缓存的部分。"""
        q = self.ln_q(self.q(x))
        k_low = self.k(x)
        v_low = self.v(x)
        k = self.ln_k(self.k_up(k_low) * self.k_emb(tokens))
        v = self.ln_v(torch.tanh(self.v_up(v_low)) * self.v_emb(tokens))
        return q, k, v, (k_low, v_low)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = x.shape
        q, k, v, _ = self.project(x, tokens)
        attended = F.scaled_dot_product_attention(
            q.unsqueeze(1),
            k.unsqueeze(1),
            v.unsqueeze(1),
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        return self.out(attended.squeeze(1))

    def init_cache(self, batch: int, length: int, device, dtype) -> DEACache:
        return DEACache(
            k=torch.zeros(batch, length, self.head_dim, device=device, dtype=dtype),
            v=torch.zeros(batch, length, self.d_model, device=device, dtype=dtype),
        )

    def step(self, x: torch.Tensor, tokens: torch.Tensor, cache: DEACache) -> torch.Tensor:
        """单 token 前向，查询当前步并追加到缓存。

        x 形状 (B, 1, D)，tokens 形状 (B, 1)，返回 (B, 1, D)。
        """
        q, k, v, _ = self.project(x, tokens)
        cache.k[:, cache.length] = k[:, 0].to(cache.k.dtype)
        cache.v[:, cache.length] = v[:, 0].to(cache.v.dtype)
        cache.length += 1

        keys = cache.k[:, : cache.length]
        values = cache.v[:, : cache.length]
        scores = (q[:, 0:1] @ keys.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        attended = torch.softmax(scores, dim=-1) @ values
        return self.out(attended)
