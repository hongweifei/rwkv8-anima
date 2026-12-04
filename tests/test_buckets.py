"""比例分桶、变长码序列与分桶组批的检查。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anima.data import (
    AnimeImageDataset,
    BucketBatchSampler,
    CodeDataset,
    assign_bucket,
    collate,
    crop_to_aspect,
    make_buckets,
)
from anima.tokens import TokenLayout

GRIDS = [[8, 8], [6, 8], [8, 6], [8, 4]]


def test_assign_bucket_prefers_closest_aspect() -> None:
    buckets = make_buckets(GRIDS, downsample=8)
    assert assign_bucket(256, 256, buckets) == (8, 8)
    assert assign_bucket(180, 256, buckets) == (8, 6)
    assert assign_bucket(256, 180, buckets) == (6, 8)
    assert assign_bucket(120, 256, buckets) == (8, 4)


def test_crop_to_aspect_keeps_target_shape() -> None:
    image = Image.new("RGB", (300, 200), color=(10, 20, 30))
    cropped = crop_to_aspect(image, 128, 192)
    assert cropped.size == (128, 192)


def _make_dataset(root: Path, sizes: list[tuple[int, int]]) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    lines = []
    for index, (width, height) in enumerate(sizes):
        post_id = str(1000 + index)
        Image.new("RGB", (width, height), color=(index * 20 % 255, 0, 0)).save(root / "images" / f"{post_id}.jpg")
        lines.append(json.dumps({"post_id": post_id, "tags": ["1girl", "smile"], "size": [width, height]}))
    (root / "tags.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_bucket_sampler_groups_sizes(tmp_path: Path) -> None:
    sizes = [(256, 256)] * 4 + [(180, 256)] * 2 + [(256, 180)] * 2 + [(120, 256)] * 2
    _make_dataset(tmp_path, sizes)
    dataset = AnimeImageDataset(tmp_path, make_buckets(GRIDS, downsample=8))
    sampler = BucketBatchSampler(dataset.assignments, batch_size=2, shuffle=False, drop_last=True)

    batches = list(sampler)
    assert len(batches) == len(sampler) == 5
    for batch in batches:
        shapes = {dataset[index].shape for index in batch}
        assert len(shapes) == 1


def test_code_dataset_variable_length(tmp_path: Path) -> None:
    sizes = [(256, 256), (180, 256), (256, 180), (120, 256)]
    _make_dataset(tmp_path, sizes)
    layout = TokenLayout(n_image=64, n_tag=10, n_grid=4)
    lengths = np.array([64, 48, 48, 32], dtype=np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    codes = np.concatenate([np.arange(length, dtype=np.uint16) for length in lengths])
    grids = np.array([[8, 8], [8, 6], [6, 8], [8, 4]], dtype=np.int16)
    np.savez(tmp_path / "codes.npz", codes=codes, offsets=offsets, grids=grids)

    vocab = ["1girl", "smile"]
    dataset = CodeDataset(tmp_path, layout, vocab, max_tags=4)
    assert dataset.sequence_length(0) == 1 + 4 + 1 + 2 + 64 + 2
    assert dataset.sequence_length(3) == 1 + 4 + 1 + 2 + 32 + 2

    sample = dataset[0]
    assert sample["input_ids"].shape == (dataset.sequence_length(0) - 1,)
    assert sample["targets"].max() < layout.vocab_size
    assert int(sample["loss_mask"].sum()) == 66
    # 序列结构为 [BOS, 标签…, SEP, IMG_START, GRID, 码…, IMG_END, EOS]
    tokens = sample["input_ids"]
    assert int(tokens[0]) == layout.bos
    assert int(tokens[5]) == layout.sep
    assert int(tokens[6]) == layout.img_start
    assert int(tokens[7]) == layout.grid_id(dataset.grid_index[(8, 8)])
    assert int(sample["targets"][-2]) == layout.img_end
    assert int(sample["targets"][-1]) == layout.eos

    sampler = BucketBatchSampler(dataset.assignments, batch_size=1, shuffle=False, drop_last=True)
    for batch in sampler:
        stacked = collate([dataset[index] for index in batch])
        assert stacked["input_ids"].shape[1] == dataset.sequence_length(batch[0]) - 1


def test_bucket_sampler_covers_all_samples(tmp_path: Path) -> None:
    sizes = [(256, 256)] * 7 + [(180, 256)] * 3
    _make_dataset(tmp_path, sizes)
    dataset = AnimeImageDataset(tmp_path, make_buckets(GRIDS, downsample=8))
    sampler = BucketBatchSampler(dataset.assignments, batch_size=2, shuffle=True, drop_last=True)
    seen = [index for batch in sampler for index in batch]
    assert len(seen) == len(set(seen)) == 8
    assert len(dataset.assignments) == len(sizes)


def test_bucket_sampler_respects_allowed(tmp_path: Path) -> None:
    sizes = [(256, 256)] * 6 + [(180, 256)] * 4
    _make_dataset(tmp_path, sizes)
    dataset = AnimeImageDataset(tmp_path, make_buckets(GRIDS, downsample=8))
    allowed = [0, 2, 4, 6, 8]
    sampler = BucketBatchSampler(
        dataset.assignments, batch_size=2, shuffle=True, drop_last=False, allowed=allowed
    )
    seen = [index for batch in sampler for index in batch]
    assert set(seen) == set(allowed)
    assert len(seen) == len(set(seen))
    assert len(sampler) == len(list(sampler)) == 3
