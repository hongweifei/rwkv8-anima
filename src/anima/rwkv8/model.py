"""离散图像自回归模型：以标签为条件，逐 token 生成 VQ 图像码。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..tokens import TokenLayout
from .block import RWKV8Block
from .rosa import EmbedROSA, ROSAState, rosa_batch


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
    # 在这些层上额外并联一个 EmbedAttention 头
    embed_attn_layers: tuple[int, ...] = ()
    # 各层 embed_attn 共用同一张按 token 索引的调制表，对应 MSA2 的头共享 KV 记录
    embed_attn_shared: bool = False

    @property
    def head_size(self) -> int:
        return self.d_model // self.n_head


class AnimaLM(nn.Module):
    """RWKV-8 主干 + 输出头。输出维为 n_image+1，末位表示图像结束符。"""

    def __init__(self, cfg: AnimaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.layout.vocab_size, cfg.d_model)
        head_dim = 256
        if cfg.embed_attn_shared and cfg.embed_attn_layers:
            # 共享表由主干注册一次，各层以引用方式复用，参数量与优化器状态只保留一份
            self.embed_k_emb = nn.Embedding(cfg.layout.vocab_size, head_dim)
            self.embed_v_emb = nn.Embedding(cfg.layout.vocab_size, cfg.d_model)
            nn.init.ones_(self.embed_k_emb.weight)
            nn.init.ones_(self.embed_v_emb.weight)
        else:
            self.embed_k_emb = None
            self.embed_v_emb = None
        self.blocks = nn.ModuleList(
            RWKV8Block(
                cfg.d_model,
                cfg.n_head,
                cfg.ffn_ratio,
                vocab_size=cfg.layout.vocab_size if cfg.deepembed else 0,
                chunk=cfg.chunk,
                embed_attn_vocab=cfg.layout.vocab_size if index in cfg.embed_attn_layers else 0,
                embed_k_emb=self.embed_k_emb if index in cfg.embed_attn_layers else None,
                embed_v_emb=self.embed_v_emb if index in cfg.embed_attn_layers else None,
            )
            for index in range(cfg.n_layer)
        )
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.layout.vocab_size, bias=False)
        self.rosa_emb = EmbedROSA(cfg.layout.vocab_size, cfg.d_model) if cfg.rosa else None

    @property
    def eos_target(self) -> int:
        return self.cfg.layout.eos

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

    def _embed(self, tokens: torch.Tensor, rosa_out: torch.Tensor | None = None) -> torch.Tensor:
        x = self.emb(tokens)
        if self.rosa_emb is not None:
            if rosa_out is None:
                rosa_out = rosa_batch(tokens)
            x = x + self.rosa_emb(rosa_out)
        return x

    def init_state(self, batch: int, length: int, device, dtype) -> list[dict]:
        return [block.init_state(batch, length, device, dtype) for block in self.blocks]

    def step(self, tokens: torch.Tensor, states: list[dict], rosa_out: torch.Tensor | None = None) -> torch.Tensor:
        """单 token 前向。tokens 形状 (B, 1)，返回 (B, 1, vocab) 的 logits。"""
        x = self._embed(tokens, rosa_out)
        for block, state in zip(self.blocks, states):
            x = block.step(x, tokens, state)
        return self.head(self.ln_out(x))

    @torch.no_grad()
    def generate_batch(
        self,
        prefix: torch.Tensor,
        n_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
        stop_tokens: set[int] | None = None,
        allowed_tokens: set[int] | None = None,
    ) -> list[list[int]]:
        """按批做增量采样，每个样本在遇到停止符后停止记录，返回各自的 token 序列。

        allowed_tokens 限定可选范围，用于纯图像段采样时屏蔽文本与结构标记。
        状态只前进一次，逐 token 的代价与已有长度无关；同批样本共享前缀长度。
        """
        stop = set(stop_tokens) if stop_tokens is not None else {self.eos_target}
        allow = None
        if allowed_tokens is not None:
            allow = torch.zeros(self.cfg.layout.vocab_size, dtype=torch.bool, device=prefix.device)
            allow[list(allowed_tokens)] = True
        self.eval()
        device = prefix.device
        batch, prefix_len = prefix.shape
        states = self.init_state(batch, prefix_len + n_tokens, device, self.head.weight.dtype)

        rosa = ROSAState() if self.rosa_emb is not None else None
        codes: list[list[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        for position in range(prefix_len):
            column = prefix[:, position : position + 1]
            hint = None
            if rosa is not None:
                values = [rosa.push(int(token)) for token in column[:, 0].tolist()]
                hint = torch.tensor(values, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.step(column, states, hint)

        for _ in range(n_tokens):
            scores = logits[:, -1] / max(temperature, 1e-5)
            if allow is not None:
                scores = scores.masked_fill(~allow, float("-inf"))
            if top_k > 0:
                kth = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1).values[:, -1:]
                scores = scores.masked_fill(scores < kth, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            # 抽样固定在 CPU 上执行，避免与设备端随机数发生器耦合
            nxt = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(device)
            for row, token in enumerate(nxt[:, 0].tolist()):
                if finished[row]:
                    continue
                if token in stop:
                    finished[row] = True
                else:
                    codes[row].append(token)
            if all(finished):
                break
            hint = None
            if rosa is not None:
                values = [rosa.push(int(token)) for token in nxt[:, 0].tolist()]
                hint = torch.tensor(values, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.step(nxt, states, hint)
        return codes

    @torch.no_grad()
    def generate(
        self,
        prefix: torch.Tensor,
        n_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
        stop_tokens: set[int] | None = None,
        allowed_tokens: set[int] | None = None,
    ) -> list[int]:
        """按前缀逐 token 采样，遇到停止符即停止。"""
        return self.generate_batch(
            prefix, n_tokens, temperature, top_k, generator, stop_tokens, allowed_tokens
        )[0]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
