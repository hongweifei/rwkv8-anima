"""按配置实测一步训练耗时，用于在正式训练前确定轮次。

用法：python scripts/bench_gpu.py --vq-config configs/vq-256-3s.yaml --ar-config configs/ar.yaml
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from anima.config import load_config
from anima.data.buckets import DEFAULT_BUCKETS, make_buckets
from anima.device import describe_device, maybe_autocast, resolve_device, synchronize
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.rwkv8.rosa import rosa_batch
from anima.tokens import TokenLayout
from anima.vq import RVQVAE


def time_step(action, device: torch.device, warmup: int = 1, iters: int = 3) -> float:
    for _ in range(warmup):
        action()
    synchronize(device)
    started = time.time()
    for _ in range(iters):
        action()
    synchronize(device)
    return (time.time() - started) / iters * 1000


def sample_count(data_root: Path) -> int:
    path = data_root / "tags.jsonl"
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def bench_vq(path: Path, data_root: Path, device: torch.device) -> None:
    config = load_config(path)
    buckets = make_buckets(config.get("buckets", DEFAULT_BUCKETS), config["downsample"])
    model = RVQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
        n_stages=config.get("n_stages", 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    total = sample_count(data_root)
    batch = config["batch_size"]

    for bucket in buckets:
        images = torch.randn(batch, 3, bucket.height, bucket.width, device=device)

        def action() -> None:
            output = model(images)
            output["loss"].backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step_ms = time_step(action, device)
        per_epoch = step_ms / 1000 * (total // batch) if total else 0.0
        print(
            f"量化器 {bucket.width}×{bucket.height} 每步 {step_ms:.0f} ms，"
            f"{batch / (step_ms / 1000):.1f} 张/秒，全量一轮约 {per_epoch:.0f} 秒"
        )


def bench_ar(path: Path, data_root: Path, device: torch.device) -> None:
    config = load_config(path)
    layout = TokenLayout(n_image=config["codebook_size"], n_tag=2000, n_stage=config.get("n_stages", 1))
    arch = AnimaConfig(
        layout=layout,
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        ffn_ratio=config["ffn_ratio"],
        deepembed=config["deepembed"],
        chunk=config["chunk"],
        rosa=config.get("rosa", False),
        embed_attn_layers=tuple(config.get("embed_attn_layers", ())),
        embed_attn_shared=config.get("embed_attn_shared", False),
    )
    model = AnimaLM(arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    batch = config["batch_size"]
    total = sample_count(data_root)
    n_stages = layout.n_stage

    for height, width in config.get("buckets", DEFAULT_BUCKETS):
        # 与 CodeDataset.sequence_length 同一口径：标签前缀 + 各级码与级标记 + 图像结束与序列结束
        steps = config["max_tags"] + 4 + n_stages * (height * width + 1) + 2
        inputs = torch.randint(0, layout.vocab_size, (batch, steps - 1), device=device)
        targets = torch.randint(0, layout.n_image + 1, (batch, steps - 1), device=device)
        # 训练时 ROSA 由数据集预先算好并缓存，这里同样在计时之外先算一次
        predicted = rosa_batch(inputs) if arch.rosa else None

        def action() -> None:
            with maybe_autocast(device, True):
                _, loss = model(inputs, targets, predicted=predicted)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step_ms = time_step(action, device)
        per_epoch = step_ms / 1000 * (total // batch) if total else 0.0
        print(
            f"主干 {height}×{width} 码（{n_stages} 级，序列 {steps}）每步 {step_ms:.0f} ms，"
            f"{batch / (step_ms / 1000):.1f} 张/秒，全量一轮约 {per_epoch:.0f} 秒"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vq-config", type=Path, default=Path("configs/vq-256-3s.yaml"))
    parser.add_argument("--ar-config", type=Path, default=Path("configs/ar.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    options = parser.parse_args()

    device = resolve_device("auto")
    print(f"设备: {describe_device(device)}，样本 {sample_count(options.data)}")
    bench_vq(options.vq_config, options.data, device)
    bench_ar(options.ar_config, options.data, device)


if __name__ == "__main__":
    main()
