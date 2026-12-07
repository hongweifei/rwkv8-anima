"""增量推理的实测速度：按实际训练配置建模型，生成一批 64×64 码网格。

用法：uv run python scripts/bench_generate.py --batch 4 --tokens 4096
"""

from __future__ import annotations

import argparse
import time

import torch

from anima.device import describe_device, peak_memory, resolve_device, synchronize
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=64 * 64)
    parser.add_argument("--codebook", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--embed-attn", action="store_true", default=True)
    options = parser.parse_args()

    device = resolve_device()
    print(f"设备: {describe_device(device)}")
    layout = TokenLayout(n_image=options.codebook, n_tag=4000)
    config = AnimaConfig(
        layout=layout,
        d_model=768,
        n_layer=options.layers,
        n_head=12,
        ffn_ratio=4.0,
        deepembed=True,
        rosa=True,
        embed_attn_layers=tuple(range(options.layers)) if options.embed_attn else (),
        chunk=48,
        grad_checkpoint=False,
    )
    model = AnimaLM(config).to(device).eval()

    prefix = torch.zeros(options.batch, 26, dtype=torch.long, device=device)
    prefix[:, 0] = layout.bos
    prefix[:, -1] = layout.sep

    with torch.no_grad():
        model.generate_batch(prefix, 8, temperature=1.0, top_k=8)
        synchronize(device)
        started = time.time()
        codes = model.generate_batch(prefix, options.tokens, temperature=1.0, top_k=8)
        synchronize(device)
        elapsed = time.time() - started

    print(
        f"生成 {options.batch} 张 {options.tokens} 码：{elapsed:.1f} 秒，"
        f"单张 {elapsed / options.batch:.2f} 秒，{options.tokens * options.batch / elapsed:.0f} 码/秒"
    )
    print(f"码长 {[len(row) for row in codes]}，峰值显存 {peak_memory(device):.2f} GiB")


if __name__ == "__main__":
    main()
