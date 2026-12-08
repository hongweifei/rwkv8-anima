"""训练用数据集：像素数据集与离散码数据集。

两者都按比例分桶工作：像素数据集按桶裁切缩放，码数据集按桶记录码网格，
因此单张图的码数可以不同，同一批内保持一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..tokens import TokenLayout
from .buckets import Bucket, assign_bucket, crop_to_aspect


def _read_records(root: Path) -> list[dict]:
    with (root / "tags.jsonl").open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_tag_vocab(root: Path, min_count: int = 20, max_size: int = 10000) -> list[str]:
    """按出现频次截取标签词表，写入 tag_vocab.json。"""
    counts: dict[str, int] = {}
    for record in _read_records(root):
        for tag in record["tags"]:
            counts[tag] = counts.get(tag, 0) + 1
    ordered = sorted((tag for tag, count in counts.items() if count >= min_count), key=lambda t: -counts[t])
    vocab = ordered[:max_size]
    (root / "tag_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab


def load_tag_vocab(root: Path) -> list[str]:
    return json.loads((root / "tag_vocab.json").read_text(encoding="utf-8"))


def _image_size(root: Path, record: dict) -> tuple[int, int]:
    stored = record.get("size")
    if stored:
        return int(stored[0]), int(stored[1])
    with Image.open(root / "images" / f"{record['post_id']}.jpg") as image:
        return image.size


class AnimeImageDataset(Dataset):
    """返回 [-1, 1] 区间的图像张量，供分词器训练使用。"""

    def __init__(self, root: Path, buckets: list[Bucket]) -> None:
        self.root = Path(root)
        self.buckets = buckets
        self.records = _read_records(self.root)
        self.assignments = [
            assign_bucket(*_image_size(self.root, record), buckets) for record in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        record = self.records[index]
        with Image.open(self.root / "images" / f"{record['post_id']}.jpg") as raw:
            image = raw.convert("RGB")
        grid = self.assignments[index]
        bucket = next(item for item in self.buckets if item.grid == grid)
        image = crop_to_aspect(image, bucket.width, bucket.height)
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(array).permute(2, 0, 1)


class CodeDataset(Dataset):
    """返回标签条件序列与图像码预测目标，码数随图像比例变化。

    rosa 为真时同时返回 ROSA 对该序列给出的下一 token 预测，逐条计算并在进程内缓存，
    避免训练循环里重复做纯 Python 的后缀自动机运算。
    """

    def __init__(
        self,
        root: Path,
        layout: TokenLayout,
        vocab: list[str],
        max_tags: int = 24,
        rosa: bool = False,
    ) -> None:
        self.root = Path(root)
        self.layout = layout
        self.max_tags = max_tags
        self.rosa = rosa
        self.rosa_cache: dict[int, np.ndarray] = {}
        self.tag_index = {tag: index for index, tag in enumerate(vocab)}
        self.records = _read_records(self.root)

        cache = np.load(self.root / "codes.npz")
        codes = cache["codes"]
        if codes.ndim == 1:
            codes = codes[None, :]
        self.codes = codes
        self.offsets = cache["offsets"]
        self.grids = cache["grids"]
        if len(self.offsets) != len(self.records) + 1:
            raise ValueError(f"码本数量 {len(self.offsets) - 1} 与标签记录数 {len(self.records)} 不一致")
        self.n_stages = layout.n_stage
        if self.codes.shape[0] != self.n_stages:
            raise ValueError(f"码缓存 {self.codes.shape[0]} 级与词表的 {self.n_stages} 级不一致")

        self.prefix_len = 1 + max_tags + 1 + 2
        self.assignments = [tuple(int(value) for value in grid) for grid in self.grids]
        # 网格标记按排序后的桶顺序分配，训练与采样两侧用同一份顺序
        self.grids_order = sorted(set(self.assignments))
        self.grid_index = {grid: index for index, grid in enumerate(self.grids_order)}
        if len(self.grids_order) > layout.n_grid:
            raise ValueError(f"比例桶 {len(self.grids_order)} 个，超过词表预留的网格标记")

    def __len__(self) -> int:
        return len(self.records)

    def grid_of(self, index: int) -> tuple[int, int]:
        return self.assignments[index]

    def sequence_length(self, index: int) -> int:
        span = int(self.offsets[index + 1] - self.offsets[index])
        return self.prefix_len + self.n_stages * (span + 1) + 2

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        layout = self.layout
        start, stop = int(self.offsets[index]), int(self.offsets[index + 1])
        span = stop - start
        total = self.prefix_len + self.n_stages * (span + 1) + 2
        sequence = np.full(total, layout.pad, dtype=np.int64)
        sequence[0] = layout.bos
        # 词表下标即词频排名，按序号升序截断可优先保留最具代表性的标签
        tag_ids = sorted(self.tag_index[tag] for tag in self.records[index]["tags"] if tag in self.tag_index)
        for position, tag_id in enumerate(tag_ids[: self.max_tags]):
            sequence[1 + position] = layout.tag_id(tag_id)
        sequence[self.prefix_len - 3] = layout.sep
        sequence[self.prefix_len - 2] = layout.img_start
        sequence[self.prefix_len - 1] = layout.grid_id(self.grid_index[self.assignments[index]])
        # 残差按级排列：级标记之后紧跟该级全部码字，级与级之间不交错
        cursor = self.prefix_len
        for stage in range(self.n_stages):
            sequence[cursor] = layout.level_id(stage)
            sequence[cursor + 1 : cursor + 1 + span] = self.codes[stage, start:stop]
            cursor += span + 1
        sequence[cursor] = layout.img_end
        sequence[cursor + 1] = layout.eos

        inputs = sequence[:-1]
        targets = sequence[1:].copy()
        # 前缀部分的损失不计入，只监督图像码、图像段结束与序列结束
        targets[: self.prefix_len - 1] = -100

        sample = {
            "input_ids": torch.from_numpy(inputs),
            "targets": torch.from_numpy(targets),
            "loss_mask": torch.from_numpy((targets != -100).astype(np.float32)),
        }
        if self.rosa:
            sample["rosa"] = torch.from_numpy(self._rosa_ids(index, inputs))
        return sample

    def _rosa_ids(self, index: int, inputs: np.ndarray) -> np.ndarray:
        cached = self.rosa_cache.get(index)
        if cached is None:
            from ..rwkv8.rosa import rosa_sequence

            cached = np.asarray(rosa_sequence(inputs.tolist()), dtype=np.int64)
            self.rosa_cache[index] = cached
        return cached


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}