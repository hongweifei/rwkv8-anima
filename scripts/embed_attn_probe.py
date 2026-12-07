"""对照实验：embed_attn 跨层共享 token 表与逐层独立表，在同一数据与步数下的损失差异。

共享把 embed_attn 的 token 调制表从 16 份压到 1 份，省下约 507M 参数。本脚本用相同的
初始化种子各训固定步数，比较损失曲线，判断表达力损失是否可接受。
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from anima.data import CodeDataset, collate
from anima.device import autocast_dtype, describe_device, maybe_autocast, resolve_device
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--layers", type=int, default=4)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--lr", type=float, default=2.5e-4)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

device = resolve_device("auto")
print(f"设备: {describe_device(device)}，步数 {args.steps}，层数 {args.layers}", flush=True)

layout = TokenLayout(n_image=16384, n_tag=10000, n_grid=4)
vocab = json.loads(Path("data/dataset/tag_vocab.json").read_text(encoding="utf-8"))
dataset = CodeDataset(Path("data/dataset"), layout, vocab, max_tags=40)
loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=8, collate_fn=collate, drop_last=True)
print(f"样本 {len(dataset)}，每批 {args.batch}", flush=True)

use_amp = True


def build(share: bool) -> AnimaLM:
    torch.manual_seed(args.seed)
    config = AnimaConfig(
        layout=layout,
        d_model=1024,
        n_layer=args.layers,
        n_head=16,
        embed_attn_layers=tuple(range(args.layers)),
        embed_attn_shared=share,
        grad_checkpoint=False,
    )
    return AnimaLM(config).to(device)


for share in (False, True):
    model = build(share)
    total = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_dtype(device) == torch.float16)
    model.train()
    step = 0
    started = time.time()
    running = 0.0
    marks = []
    while step < args.steps:
        for sample in loader:
            inputs = sample["input_ids"].to(device, non_blocking=True)
            targets = sample["targets"].to(device, non_blocking=True)
            mask = sample["loss_mask"].to(device, non_blocking=True)
            with maybe_autocast(device, use_amp):
                _, loss = model(inputs, targets, mask)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            step += 1
            if step % 500 == 0:
                marks.append((step, running / 500))
                print(f"共享={share} 步 {step}: 平均损失 {running / 500:.4f}", flush=True)
                running = 0.0
            if step >= args.steps:
                break
    print(f"共享={share} 完成，参数 {total / 1e6:.1f}M，耗时 {time.time() - started:.0f}s", flush=True)
    del model, optimizer
    torch.cuda.empty_cache()
