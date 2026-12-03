"""ROSA 与定义级暴力实现的对照，以及嵌入层的行为检查。"""

from __future__ import annotations

import random

import torch

from anima.rwkv8.rosa import EmbedROSA, rosa_batch, rosa_sequence


def rosa_reference(tokens: list[int]) -> list[int]:
    """按定义直接枚举：取最长且在更早位置出现过的后缀，输出其后继 token。

    长度从长到短试，命中即停；同一长度下取后继位置最靠后的那次出现。
    """
    n = len(tokens)
    outputs = []
    for i in range(n):
        value = -1
        for length in range(i, 0, -1):
            suffix = tokens[i - length + 1 : i + 1]
            followers = [
                start + length
                for start in range(0, i - length + 1)
                if tokens[start : start + length] == suffix
            ]
            if followers:
                value = tokens[max(followers)]
                break
        outputs.append(value)
    return outputs


def test_matches_reference_on_repetitions() -> None:
    cases = [
        [1, 2, 1, 2],
        [1, 2, 1, 2, 3],
        [5, 5, 5, 5],
        [1, 2, 3, 1, 2, 3, 9],
        [7, 7, 8, 7, 7, 8, 9],
        [1, 2, 3, 4, 5],
    ]
    for tokens in cases:
        assert rosa_sequence(tokens) == rosa_reference(tokens), tokens


def test_matches_reference_on_random_sequences() -> None:
    generator = random.Random(11)
    for _ in range(120):
        length = generator.randint(1, 24)
        tokens = [generator.randint(0, 3) for _ in range(length)]
        assert rosa_sequence(tokens) == rosa_reference(tokens), tokens


def test_prediction_uses_prefix_only() -> None:
    """位置 i 的输出只依赖前 i+1 个 token，改动后续 token 不影响它。"""
    tokens = [1, 2, 1, 2, 3, 1, 2]
    baseline = rosa_sequence(tokens)
    perturbed = rosa_sequence(tokens[:-1] + [9])
    assert perturbed[:-1] == baseline[:-1]


def test_batch_matches_single() -> None:
    rows = [[1, 2, 1, 2, 3, 1], [4, 4, 4, 4, 4, 4], [7, 8, 7, 8, 7, 8]]
    batch = torch.tensor(rows, dtype=torch.long)
    actual = rosa_batch(batch)
    expected = torch.tensor([rosa_sequence(row) for row in rows], dtype=torch.long)
    assert torch.equal(actual, expected)


def test_embed_starts_at_zero_and_masks_missing() -> None:
    module = EmbedROSA(16, 8)
    predicted = torch.tensor([[3, -1, 5]])
    assert torch.all(module(predicted) == 0.0)

    with torch.no_grad():
        module.emb.weight.fill_(0.5)
    out = module(predicted)
    assert torch.all(out[0, 1] == 0.0)
    assert torch.all(out[0, 0] == 0.5)
