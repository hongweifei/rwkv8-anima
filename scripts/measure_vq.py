"""测量量化器在旧新分片上的重建损失，判断旧码本能否直接用于扩充后的数据。"""

from pathlib import Path

import torch
import torch.nn.functional as F

from anima.data import AnimeImageDataset
from anima.data.buckets import make_buckets
from anima.device import resolve_device
from anima.vq import RVQVAE

device = resolve_device()
state = torch.load("out/vq-15w/best-clean.pt", map_location="cpu", weights_only=False)
config = state["config"]
model = RVQVAE(
    downsample=config["downsample"],
    base_channels=config["base_channels"],
    latent_dim=config["latent_dim"],
    codebook_size=config["codebook_size"],
    usage_decay=config.get("usage_decay", 0.99),
)
model.load_state_dict(state["model"])
model.to(device).eval()
print(f"量化器 压缩 {config['downsample']} 码本 {config['codebook_size']} 通道 {config['base_channels']} 潜维 {config['latent_dim']}")

buckets = make_buckets([[32, 32], [24, 32], [32, 24], [18, 32]], config["downsample"])
dataset = AnimeImageDataset(Path("data/dataset"), buckets)
square = [index for index, grid in enumerate(dataset.assignments) if tuple(grid) == (32, 32)]
print(f"32×32 桶样本 {len(square)}")

for name, picked in [("旧分片", square[:64]), ("新分片", square[-64:])]:
    losses = []
    perplexities = []
    with torch.no_grad():
        for start in range(0, len(picked), 8):
            batch = torch.stack([dataset[index] for index in picked[start : start + 8]]).to(device)
            output = model(batch)
            losses.append(F.l1_loss(output["reconstruction"], batch).item())
            perplexities.append(output["perplexity"].item())
    print(f"{name}: L1 {sum(losses) / len(losses):.4f}，困惑度 {sum(perplexities) / len(perplexities):.0f}")
