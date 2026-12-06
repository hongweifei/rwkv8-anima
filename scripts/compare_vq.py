"""对比新旧分词器的重建质量：同一批 32×32 桶图像，输出并排图与客观指标。"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anima.data import AnimeImageDataset
from anima.data.buckets import make_buckets
from anima.device import resolve_device
from anima.vq import VQVAE

COUNT = 4
device = resolve_device()

buckets = make_buckets([[32, 32], [24, 32], [32, 24], [18, 32]], 16)
dataset = AnimeImageDataset(Path("data/dataset"), buckets)
picked = [index for index, grid in enumerate(dataset.assignments) if tuple(grid) == (32, 32)][:COUNT]
images = torch.stack([dataset[index] for index in picked]).to(device)
print(f"取 {len(picked)} 张 32×32 图，索引 {picked}", flush=True)


def load(path: str) -> VQVAE:
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    model = VQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
        ema_decay=config.get("codebook_ema_decay", 0.99),
    )
    model.load_state_dict(state["model"])
    print(f"{path}: 压缩 {config['downsample']}，码本 {config['codebook_size']}", flush=True)
    return model.to(device).eval()


def report(name: str, recon: torch.Tensor) -> None:
    l1 = F.l1_loss(recon, images).item()
    mse = F.mse_loss(recon, images).item()
    psnr = 10 * np.log10(4.0 / mse)
    kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sharp = F.conv2d(recon.mean(1, keepdim=True), kernel).var().item()
    print(f"{name}: L1 {l1:.4f}，PSNR {psnr:.2f} dB，拉普拉斯方差 {sharp:.4f}", flush=True)


def to_image(tensor: torch.Tensor) -> np.ndarray:
    array = ((tensor.clamp(-1, 1) + 1) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return array


rows = [images]
kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
base = F.conv2d(images.mean(1, keepdim=True), kernel).var().item()
print(f"原图: 拉普拉斯方差 {base:.4f}", flush=True)

with torch.no_grad():
    for path, name in [("out/vq-15w/best-clean.pt", "旧版"), ("out/vq/best.pt", "新版")]:
        model = load(path)
        recon = model(images)["reconstruction"]
        report(name, recon)
        rows.append(recon)
        del model
        torch.cuda.empty_cache()

grid = np.concatenate([np.concatenate([to_image(item) for item in row], axis=1) for row in rows], axis=0)
Image.fromarray(grid).save("out/vq-compare.png")
print("写出 out/vq-compare.png", flush=True)
