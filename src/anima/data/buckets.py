"""比例分桶：按码网格划分尺寸，同一桶内像素尺寸一致，可直接组批。

图像尺寸以码网格 (高, 宽) 表示，像素尺寸为网格乘以分词器的压缩倍率。所有桶共用
同一套码本与同一个主干，序列长度随网格面积变化，长度差异由分桶组批吸收。
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from torch.utils.data import Sampler

Grid = tuple[int, int]

# 宽高比覆盖 1:4 到 4:1，相邻两桶间隔不超过 1.25 倍，任意比例的图与最近桶的
# 失配都不超过 1.12 倍，即裁切损失不超过一成二。网格宽高比取整时留出余量，
# 使实际间隔仍落在该上界内
DEFAULT_BUCKETS: tuple[Grid, ...] = (
    (32, 32),
    (30, 34),
    (34, 30),
    (27, 36),
    (36, 27),
    (24, 36),
    (36, 24),
    (20, 36),
    (36, 20),
    (18, 36),
    (36, 18),
    (15, 36),
    (36, 15),
    (12, 36),
    (36, 12),
    (9, 36),
    (36, 9),
)


@dataclass(frozen=True)
class Bucket:
    """一个比例桶：码网格与对应的像素尺寸。"""

    grid: Grid
    downsample: int

    @property
    def height(self) -> int:
        return self.grid[0] * self.downsample

    @property
    def width(self) -> int:
        return self.grid[1] * self.downsample

    @property
    def codes(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def aspect(self) -> float:
        return self.grid[1] / self.grid[0]


def make_buckets(grids: Sequence[Sequence[int]], downsample: int) -> list[Bucket]:
    return [Bucket((int(grid[0]), int(grid[1])), downsample) for grid in grids]


def assign_bucket(width: int, height: int, buckets: Sequence[Bucket]) -> tuple[int, int]:
    """选取裁剪面积损失最小的桶，返回其码网格。"""
    aspect = width / height
    best = min(buckets, key=lambda bucket: abs(math.log(aspect / bucket.aspect)))
    return best.grid


def crop_to_aspect(image, target_width: int, target_height: int):
    """按目标比例居中裁剪并缩放到目标尺寸。"""
    from PIL import Image

    width, height = image.size
    target_aspect = target_width / target_height
    if width / height > target_aspect:
        new_width = max(target_width, int(round(height * target_aspect)))
        left = (width - new_width) // 2
        image = image.crop((left, 0, left + new_width, height))
    else:
        new_height = max(target_height, int(round(width / target_aspect)))
        top = (height - new_height) // 2
        image = image.crop((0, top, width, top + new_height))
    return image.resize((target_width, target_height), Image.LANCZOS)


class BucketBatchSampler(Sampler[list[int]]):
    """按桶分组出批，保证每批内图像尺寸一致；每轮在桶内与批间两级打乱。

    allowed 限定可用样本下标，用于从训练集中切出验证集。
    """

    def __init__(
        self,
        assignments: Sequence[Grid],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        allowed: Sequence[int] | None = None,
    ) -> None:
        groups: dict[Grid, list[int]] = {}
        permitted = None if allowed is None else set(int(index) for index in allowed)
        for index, key in enumerate(assignments):
            if permitted is not None and index not in permitted:
                continue
            groups.setdefault(tuple(key), []).append(index)
        self.groups = groups
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.length = sum(
            len(members) // batch_size if drop_last else math.ceil(len(members) / batch_size)
            for members in groups.values()
        )

    def __iter__(self) -> Iterator[list[int]]:
        batches: list[list[int]] = []
        for members in self.groups.values():
            order = list(members)
            if self.shuffle:
                random.shuffle(order)
            if self.drop_last:
                order = order[: len(order) - len(order) % self.batch_size]
            for start in range(0, len(order), self.batch_size):
                batches.append(order[start : start + self.batch_size])
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return self.length
