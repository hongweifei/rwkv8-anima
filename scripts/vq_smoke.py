"""量化器收敛冒烟：128px、300 步，观察损失与码本困惑度走向。

用法：uv run python scripts/vq_smoke.py --data data/dataset --steps 300
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from anima.data import AnimeImageDataset, BucketBatchSampler, make_buckets
from anima.device import describe_device, maybe_autocast, resolve_device
from anima.vq import RVQVAE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dataset")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    options = parser.parse_args()

    device = resolve_device()
    print(f"设备: {describe_device(device)}")
    buckets = make_buckets([[16, 16], [12, 16]], 8)
    dataset = AnimeImageDataset(options.data, buckets)
    sampler = BucketBatchSampler(dataset.assignments, options.batch, shuffle=True, drop_last=True)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=8)

    model = RVQVAE(downsample=8, base_channels=128, latent_dim=256, codebook_size=4096).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, betas=(0.5, 0.9), weight_decay=0.0)

    step = 0
    for images in loader:
        images = images.to(device, non_blocking=True)
        with maybe_autocast(device, True):
            output = model(images)
            loss = output["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 30 == 0:
            print(
                f"step {step} loss {loss.item():.3f} recon {output['recon_loss'].item():.3f} "
                f"vq {output['vq_loss'].item():.3f} ppl {output['perplexity'].item():.0f}",
                flush=True,
            )
        if step >= options.steps:
            break


if __name__ == "__main__":
    main()
