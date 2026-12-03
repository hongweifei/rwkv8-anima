"""ROSA（Rapid Online Suffix Automaton）在线后缀自动机。

按官方发布的伪代码实现（RWKV-LM/RWKV-v8/README.md 与 251016_rosa_1bit_run.py 中的
rosa 函数逐项对应）：对序列的每个位置，在在线构建的后缀自动机上找到「已出现过的
最长后缀」，输出该后缀上一次出现位置之后紧跟的那个 token；找不到时输出 -1。

该算子无参数、不可导，只依赖离散 token 序列，因此可作为特征的来源：把它的输出经
一张嵌入表映射后加到主干输入上，梯度只流经嵌入表。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def rosa_sequence(tokens: Sequence[int]) -> list[int]:
    """对单条序列计算 ROSA 的输出，返回与输入等长、找不到匹配时为 -1 的列表。"""
    n = len(tokens)
    outputs = [-1] * n
    size = 2 * n + 1
    transitions: list[dict[int, int] | None] = [None] * size
    suffix_link = [-1] * size
    longest = [0] * size
    last_seen = [-1] * size
    transitions[0] = {}
    current = 0
    next_state = 1

    for position, token in enumerate(tokens):
        state = next_state
        next_state += 1
        transitions[state] = {}
        longest[state] = longest[current] + 1
        node = current
        while node != -1 and token not in transitions[node]:
            transitions[node][token] = state
            node = suffix_link[node]

        if node == -1:
            suffix_link[state] = 0
        else:
            target = transitions[node][token]
            if longest[node] + 1 == longest[target]:
                suffix_link[state] = target
            else:
                clone = next_state
                next_state += 1
                transitions[clone] = dict(transitions[target])
                longest[clone] = longest[node] + 1
                suffix_link[clone] = suffix_link[target]
                last_seen[clone] = last_seen[target]
                while node != -1 and transitions[node].get(token) == target:
                    transitions[node][token] = clone
                    node = suffix_link[node]
                suffix_link[target] = clone
                suffix_link[state] = clone

        node = current = state
        matched = -1
        while node != -1:
            if longest[node] > 0 and last_seen[node] >= 0:
                matched = tokens[last_seen[node] + 1]
                break
            node = suffix_link[node]
        outputs[position] = matched

        node = current
        while node != -1 and last_seen[node] < position:
            last_seen[node] = position
            node = suffix_link[node]

    return outputs


def rosa_batch(tokens: torch.Tensor) -> torch.Tensor:
    """按批计算 ROSA，输入形状 (B, T)，返回同形状的 long 张量。"""
    if tokens.ndim != 2:
        raise ValueError("rosa_batch 需要 (B, T) 的二维整数张量")
    rows = tokens.detach().to(torch.long).cpu()
    result = [rosa_sequence(row.tolist()) for row in rows]
    return torch.tensor(result, dtype=torch.long, device=tokens.device)


class EmbedROSA(nn.Module):
    """把 ROSA 输出映射为与隐藏维同宽的向量，找不到匹配的位置为零。

    嵌入表按 0 初始化，训练起点等价于不加入该特征；这是与官方示例的唯一差别，
    官方示例使用默认初始化。映射按 token 取值区分，因此表长为词表大小。
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.zeros_(self.emb.weight)

    def forward(self, predicted: torch.Tensor) -> torch.Tensor:
        out = self.emb(predicted.clamp_min(0))
        return out.masked_fill(predicted.eq(-1).unsqueeze(-1), 0.0)
