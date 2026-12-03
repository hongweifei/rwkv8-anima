"""离散图像自回归模型：以标签为条件，逐 token 生成 VQ 图像码。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..tokens import TokenLayout
from .block import RWKV8Block
from .rosa import EmbedROSA, rosa_batch


@dataclass(frozen=True)
class AnimaConfig:
    layout: TokenLayout
    d_model: int = 512
    n_layer: int = 10
    n_head: int = 8
    ffn_ratio: float = 4.0
    deepembed: bool = True
    chunk: int = 16
    # 训练时逐块重算前向，把激活显存压到单块的量级；序列较长时必须开启
    grad_checkpoint: bool = True
    # 在输入嵌入上叠加 ROSA（在线后缀自动机）给出的下一 token 预测
    rosa: bool = False
    # 在这些层上额外并联一个 DeepEmbedAttention 头
    dea_layers: tuple[int, ...] = ()

    @property
    def head_size(self) -> int:
        return self.d_model // self.n_head


class AnimaLM(nn.Module):
    """RWKV-8 主干 + 输出头。输出维为 n_image+1，末位表示图像结束符。"""

    def __init__(self, cfg: AnimaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.layout.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            RWKV8Block(
                cfg.d_model,
                cfg.n_head,
                cfg.ffn_ratio,
                vocab_size=cfg.layout.vocab_size if cfg.deepembed else 0,
                chunk=cfg.chunk,
                dea_vocab=cfg.layout.vocab_size if index in cfg.dea_layers else 0,
            )
            for index in range(cfg.n_layer)
        )
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.layout.n_image + 1, bias=False)
        self.rosa_emb = EmbedROSA(cfg.layout.vocab_size, cfg.d_model) if cfg.rosa else None

    @property
    def eos_target(self) -> int:
        return self.cfg.layout.n_image

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        predicted: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(idx)
        if self.rosa_emb is not None:
            # predicted 为 ROSA 给出的下一 token 预测，训练时由数据集预先算好
            x = x + self.rosa_emb(rosa_batch(idx) if predicted is None else predicted)
        recompute = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if recompute:
                x = torch.utils.checkpoint.checkpoint(block, x, idx, use_reentrant=False)
            else:
                x = block(x, idx)
        logits = self.head(self.ln_out(x))
        if targets is None:
            return logits

        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(targets.shape)
        if loss_mask is not None:
            denom = loss_mask.sum().clamp(min=1)
            loss = (loss * loss_mask).sum() / denom
        else:
            loss = loss.sum() / (targets != -100).sum().clamp(min=1)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prefix: torch.Tensor,
        n_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """按前缀逐 token 采样，遇到结束符即停止。"""
        self.eval()
        idx = prefix
        codes: list[int] = []
        for _ in range(n_tokens):
            logits = self.forward(idx)[:, -1] / max(temperature, 1e-5)
            if top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            # 抽样固定在 CPU 上执行，避免与设备端随机数发生器耦合
            nxt = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(idx.device)
            token = int(nxt.item())
            if token == self.eos_target:
                break
            codes.append(token)
            idx = torch.cat([idx, nxt], dim=1)
        return codes

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
