"""第二阶段：训练标签条件的 RWKV-8 自回归图像模型。"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .data import BucketBatchSampler, CodeDataset, load_tag_vocab
from .data.dataset import collate
from .device import autocast_dtype, describe_device, maybe_autocast, resolve_device
from .rwkv8 import AnimaConfig, AnimaLM
from .tokens import TokenLayout


def build_arch(config: dict, layout: TokenLayout) -> AnimaConfig:
    return AnimaConfig(
        layout=layout,
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        ffn_ratio=config["ffn_ratio"],
        deepembed=config["deepembed"],
        chunk=config.get("chunk", 16),
        grad_checkpoint=config.get("grad_checkpoint", True),
        rosa=config.get("rosa", False),
        embed_attn_layers=tuple(config.get("embed_attn_layers", ())),
        embed_attn_shared=config.get("embed_attn_shared", False),
    )


def train_ar(
    config_path: Path,
    resume: Path | None = None,
    weights_only: bool = False,
    epochs: int | None = None,
) -> None:
    config = load_config(config_path)
    if epochs is not None:
        # 从权重续训时按实际需要追加轮次，不必改配置文件
        config["epochs"] = epochs
    device = resolve_device(config.get("device", "auto"))
    use_amp = bool(config.get("bf16", False))
    data_root = Path(config["data"])
    out_dir = Path(config["output"])
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_tag_vocab(data_root)
    layout = TokenLayout(
        n_image=config["codebook_size"],
        n_tag=len(vocab),
        n_grid=len(config["buckets"]),
        n_stage=config.get("n_stages", 1),
    )
    dataset = CodeDataset(
        data_root, layout, vocab, max_tags=config["max_tags"], rosa=config.get("rosa", False)
    )
    # 按固定种子切出验证集，同一样本不会同时出现在两侧
    total = len(dataset)
    generator = np.random.default_rng(config.get("split_seed", 0))
    order = generator.permutation(total)
    val_size = max(1, int(total * config.get("val_ratio", 0.02)))
    val_indices = sorted(int(index) for index in order[:val_size])
    train_indices = sorted(int(index) for index in order[val_size:])

    sampler = BucketBatchSampler(
        dataset.assignments,
        config["batch_size"],
        shuffle=True,
        drop_last=True,
        allowed=train_indices,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config["num_workers"],
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        persistent_workers=config["num_workers"] > 0,
    )
    val_sampler = BucketBatchSampler(
        dataset.assignments, config["batch_size"], shuffle=False, drop_last=False, allowed=val_indices
    )
    val_loader = DataLoader(
        dataset,
        batch_sampler=val_sampler,
        num_workers=min(config["num_workers"], 4),
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )

    arch = build_arch(config, layout)
    model = AnimaLM(arch).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], betas=(0.9, 0.95), weight_decay=config["weight_decay"]
    )
    total_steps = config["epochs"] * len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["lr"],
        total_steps=total_steps,
        pct_start=config["warmup_ratio"],
        final_div_factor=config["final_div_factor"],
    )

    start_epoch = 0
    best_val = float("inf")
    if resume is not None:
        # 断点文件含优化器状态，在 CPU 上读取再逐张量拷回，避免占用显存
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        # 最佳验证损失跨训练段延续，新一段不会用更差的权重覆盖 best.pt
        best_val = state.get("val_loss", float("inf"))
        if weights_only:
            # 只复用权重：优化器与学习率调度重新开始，用于发散后换超参续训
            print(f"仅载入 {resume} 的权重，优化器与学习率调度从零开始")
        else:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch = state["epoch"] + 1
        del state

    lengths = [dataset.sequence_length(index) for index in range(len(dataset))]
    print(
        f"设备: {describe_device(device)}，参数量 {model.parameter_count() / 1e6:.1f}M，"
        f"词表 {layout.vocab_size}，序列长度 {min(lengths)}~{max(lengths)}，"
        f"训练 {len(train_indices)} 张 / 验证 {len(val_indices)} 张，每轮 {len(loader)} 步"
    )

    def evaluate() -> float:
        model.eval()
        total_loss = 0.0
        batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                loss_mask = batch["loss_mask"].to(device, non_blocking=True)
                predicted = batch["rosa"].to(device, non_blocking=True) if "rosa" in batch else None
                with maybe_autocast(device, use_amp):
                    _, loss = model(input_ids, targets, loss_mask, predicted)
                total_loss += loss.item()
                batches += 1
        return total_loss / max(batches, 1)

    # fp16 下梯度可能下溢，需要缩放；bf16 与关闭混合精度时退化为透传
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_dtype(device) == torch.float16)

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        started = time.time()
        total_loss = 0.0
        window_loss = 0.0
        window_tokens = 0
        bad_steps = 0
        progress = tqdm(loader, desc=f"第 {epoch + 1}/{config['epochs']} 轮", unit="步")
        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            loss_mask = batch["loss_mask"].to(device, non_blocking=True)
            predicted = batch["rosa"].to(device, non_blocking=True) if "rosa" in batch else None

            with maybe_autocast(device, use_amp):
                _, loss = model(input_ids, targets, loss_mask, predicted)

            # 分块时间混合在极端序列上可能出现非有限值，跳过该步并计数，连续出现即停止
            if not torch.isfinite(loss):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                progress.set_postfix(nan=bad_steps, lr=f"{scheduler.get_last_lr()[0]:.2e}")
                if bad_steps >= 5:
                    raise SystemExit(
                        f"连续 {bad_steps} 步损失非有限值，训练停止：降低 lr 或把 chunk 调小"
                    )
                continue
            bad_steps = 0

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            window_loss += loss.item()
            window_tokens += int(loss_mask.sum().item())
            if step % config["log_interval"] == 0:
                progress.set_postfix(
                    loss=f"{window_loss / config['log_interval']:.4f}",
                    tok_s=f"{window_tokens / config['log_interval']:.0f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )
                window_loss = 0.0
                window_tokens = 0

        epoch_loss = total_loss / step
        val_loss = evaluate()
        model.train()
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_loss": val_loss,
            "arch": {
                "d_model": arch.d_model,
                "n_layer": arch.n_layer,
                "n_head": arch.n_head,
                "ffn_ratio": arch.ffn_ratio,
                "deepembed": arch.deepembed,
                "grad_checkpoint": arch.grad_checkpoint,
                "rosa": arch.rosa,
                "embed_attn_layers": list(arch.embed_attn_layers),
                "embed_attn_shared": arch.embed_attn_shared,
                "chunk": arch.chunk,
            },
            "vocab": vocab,
            "codebook_size": config["codebook_size"],
            "max_tags": config["max_tags"],
            "n_stages": layout.n_stage,
            "buckets": [list(grid) for grid in sorted(set(dataset.assignments))],
            "grids": [list(grid) for grid in dataset.grids_order],
            "val_indices": val_indices,
        }
        torch.save(state, out_dir / "last.pt")
        # 验证损失非有限时不覆盖最优权重
        if math.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            torch.save(state, out_dir / "best.pt")
        print(
            f"第 {epoch + 1} 轮耗时 {time.time() - started:.0f}s，"
            f"训练损失 {epoch_loss:.4f}，验证损失 {val_loss:.4f}"
        )
