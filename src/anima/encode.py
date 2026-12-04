"""把整个数据集编码为离散码缓存，供自回归训练直接读取。

码缓存按图像在分桶中的实际码网格逐张记录，因此可以容纳不同比例的图像。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import AnimeImageDataset
from .data.buckets import DEFAULT_BUCKETS, make_buckets
from .device import resolve_device
from .vq import VQVAE


def encode_dataset(
    vq_checkpoint: Path,
    data_root: Path,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Path:
    device = resolve_device()
    state = torch.load(vq_checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    buckets = make_buckets(config.get("buckets", DEFAULT_BUCKETS), config["downsample"])
    model = VQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
        ema_decay=config.get("codebook_ema_decay", 0.99),
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()

    dataset = AnimeImageDataset(data_root, buckets)
    by_bucket: dict[tuple[int, int], list[int]] = {}
    for index, grid in enumerate(dataset.assignments):
        by_bucket.setdefault(tuple(grid), []).append(index)

    per_image: list[np.ndarray | None] = [None] * len(dataset)
    grids = np.zeros((len(dataset), 2), dtype=np.int16)

    with torch.no_grad():
        for grid, indices in tqdm(by_bucket.items(), desc="编码", unit="桶"):
            loader = DataLoader(
                Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
            position = 0
            for images in loader:
                _, codes, _, _ = model.encode(images.to(device))
                flat = codes.flatten(1).to(torch.int64).cpu().numpy().astype(np.uint16)
                for row, value in enumerate(flat):
                    target = indices[position + row]
                    per_image[target] = value
                    grids[target] = grid
                position += len(flat)

    lengths = np.array([len(value) for value in per_image], dtype=np.int64)
    offsets = np.zeros(len(dataset) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    codes = np.concatenate([value for value in per_image if value is not None])

    path = Path(data_root) / "codes.npz"
    np.savez(path, codes=codes, offsets=offsets, grids=grids)
    print(f"码本缓存 {len(codes)} 个码，{len(dataset)} 张，已写入 {path}")
    return path
