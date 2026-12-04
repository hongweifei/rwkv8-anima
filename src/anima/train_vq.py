"""第一阶段：训练矢量量化分词器。"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .data import AnimeImageDataset, BucketBatchSampler, make_buckets
from .data.buckets import DEFAULT_BUCKETS
from .device import autocast_dtype, describe_device, maybe_autocast, resolve_device
from .visual import save_image_grid
from .vq import VQVAE, PerceptualLoss


def train_vq(config_path: Path, resume: Path | None = None) -> None:
    config = load_config(config_path)
    device = resolve_device(config.get("device", "auto"))
    data_root = Path(config["data"])
    out_dir = Path(config["output"])
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets = make_buckets(config.get("buckets", DEFAULT_BUCKETS), config["downsample"])
    dataset = AnimeImageDataset(data_root, buckets)
    sampler = BucketBatchSampler(dataset.assignments, config["batch_size"], shuffle=True, drop_last=True)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    model = VQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
        restart_threshold=config.get("restart_threshold", 0.0),
        ema_decay=config.get("codebook_ema_decay", 0.99),
    ).to(device)
    perceptual_weight = config.get("perceptual_weight", 0.0)
    perceptual = PerceptualLoss().to(device) if perceptual_weight > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], betas=(0.5, 0.9), weight_decay=0.0)
    total_steps = config["epochs"] * len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["lr"], total_steps=total_steps, pct_start=0.05
    )

    start_epoch = 0
    best_loss = float("inf")
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_loss = state["best_loss"]

    # 每个比例桶各取一小批做重建观察，避免只看单一方图
    probe: dict[tuple[int, int], torch.Tensor] = {}
    for images in loader:
        height, width = images.shape[-2:]
        key = (height // config["downsample"], width // config["downsample"])
        if key not in probe:
            probe[key] = images[:4].clone()
        if len(probe) == len(buckets):
            break

    print(f"设备: {describe_device(device)}，样本 {len(dataset)}，每轮 {len(loader)} 步")

    # fp16 下梯度可能下溢，需要缩放；bf16 与关闭混合精度时退化为透传
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_dtype(device) == torch.float16)
    use_amp = bool(config.get("bf16", False))

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        started = time.time()
        progress = tqdm(loader, desc=f"第 {epoch + 1}/{config['epochs']} 轮", unit="步")
        total_loss = 0.0
        total_recon = 0.0
        total_perceptual = 0.0
        window_loss = 0.0
        window_recon = 0.0
        window_perceptual = 0.0
        for step, images in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            with maybe_autocast(device, use_amp):
                output = model(images)
                loss = output["loss"]
                recon_loss = output["recon_loss"]
                perceptual_loss = perceptual(output["reconstruction"], images) if perceptual is not None else None
                if perceptual_loss is not None:
                    loss = loss + perceptual_weight * perceptual_loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_value = loss.item()
            recon_value = recon_loss.item()
            total_loss += loss_value
            total_recon += recon_value
            window_loss += loss_value
            window_recon += recon_value
            if perceptual_loss is not None:
                perceptual_value = perceptual_loss.item()
                total_perceptual += perceptual_value
                window_perceptual += perceptual_value
            if step % config["log_interval"] == 0:
                postfix = {
                    "loss": f"{window_loss / config['log_interval']:.4f}",
                    "l1": f"{window_recon / config['log_interval']:.4f}",
                    "ppl": f"{output['perplexity'].item():.0f}",
                    "codes": f"{torch.unique(output['codes']).numel()}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                }
                if perceptual is not None:
                    postfix["perc"] = f"{window_perceptual / config['log_interval']:.4f}"
                progress.set_postfix(**postfix)
                window_loss = 0.0
                window_recon = 0.0
                window_perceptual = 0.0

        model.eval()
        with torch.no_grad():
            for (grid_h, grid_w), batch in probe.items():
                reconstruction = model(batch.to(device))["reconstruction"]
                save_image_grid(
                    reconstruction, out_dir / f"samples-epoch{epoch + 1:03d}-{grid_h}x{grid_w}.png"
                )

        # 最优检查点按 L1 重建损失挑选，与是否启用感知损失无关，两轮训练之间可比
        epoch_recon = total_recon / step
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_loss": min(best_loss, epoch_recon),
            "config": config,
        }
        torch.save(state, out_dir / "last.pt")
        if epoch_recon < best_loss:
            best_loss = epoch_recon
            torch.save(state, out_dir / "best.pt")
        summary = f"第 {epoch + 1} 轮耗时 {time.time() - started:.0f}s，L1 重建损失 {epoch_recon:.4f}"
        if perceptual is not None:
            summary += f"，感知损失 {total_perceptual / step:.4f}，总损失 {total_loss / step:.4f}"
        print(summary)
