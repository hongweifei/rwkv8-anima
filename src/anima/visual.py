"""图像网格输出，供训练过程与采样结果预览。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def save_image_grid(images: torch.Tensor, path: Path, columns: int | None = None) -> None:
    """把 [-1, 1] 区间的图像张量拼成一张 PNG。"""
    images = images.detach().float().cpu().clamp(-1, 1)
    count = images.shape[0]
    columns = columns or max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / columns)
    height, width = images.shape[-2], images.shape[-1]

    canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index in range(count):
        row, column = divmod(index, columns)
        array = (images[index].permute(1, 2, 0).numpy() + 1.0) * 127.5
        canvas[row * height : (row + 1) * height, column * width : (column + 1) * width] = array.astype(np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)
