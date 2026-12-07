"""用 CPU 检查量化器在四个比例桶上的重建质量，不占用训练显卡。

每桶取若干张图，排成上排原图、下排重建，并打印该桶的重建损失。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anima.data import AnimeImageDataset
from anima.data.buckets import make_buckets
from anima.vq import RVQVAE

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="out/vq-256-3s/best.pt")
parser.add_argument("--count", type=int, default=6)
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()

torch.set_num_threads(args.threads)

state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
config = state["config"]
model = RVQVAE(
    downsample=config["downsample"],
    base_channels=config["base_channels"],
    latent_dim=config["latent_dim"],
    codebook_size=config["codebook_size"],
    n_stages=config.get("n_stages", 1),
    usage_decay=config.get("usage_decay", 0.99),
)
model.load_state_dict(state["model"])
model.eval()

buckets = make_buckets(config.get("buckets"), config["downsample"])
dataset = AnimeImageDataset(Path("data/dataset"), buckets)
print(f"样本 {len(dataset)}，桶 {[bucket.grid for bucket in buckets]}", flush=True)


def to_image(tensor: torch.Tensor) -> np.ndarray:
    array = ((tensor.clamp(-1, 1) + 1) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
    return array


for bucket in buckets:
    picked = [index for index, grid in enumerate(dataset.assignments) if tuple(grid) == bucket.grid][: args.count]
    if not picked:
        continue
    batch = torch.stack([dataset[index] for index in picked])
    with torch.no_grad():
        output = model(batch)
    recon = output["reconstruction"]
    loss = F.l1_loss(recon, batch).item()
    mse = F.mse_loss(recon, batch).item()
    psnr = 10 * np.log10(4.0 / mse)
    kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
    sharp_recon = F.conv2d(recon.mean(1, keepdim=True), kernel).var().item()
    sharp_origin = F.conv2d(batch.mean(1, keepdim=True), kernel).var().item()
    print(
        f"{bucket.grid[0]}×{bucket.grid[1]}: L1 {loss:.4f}，PSNR {psnr:.2f} dB，"
        f"锐度 {sharp_recon:.4f}（原图 {sharp_origin:.4f}，保留 {sharp_recon / sharp_origin:.0%}）",
        flush=True,
    )
    top = np.concatenate([to_image(item) for item in batch], axis=1)
    bottom = np.concatenate([to_image(item) for item in recon], axis=1)
    path = Path("out") / f"vq-report-{bucket.grid[0]}x{bucket.grid[1]}.png"
    Image.fromarray(np.concatenate([top, bottom], axis=0)).save(path)
    print(f"写出 {path}", flush=True)
