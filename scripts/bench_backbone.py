"""在 5090 上实测 551M 主干的步时与峰值显存，用于确定批大小。"""

import time

import torch

from anima.device import resolve_device
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout

layout = TokenLayout(n_image=16384, n_tag=2000, n_grid=4)
device = resolve_device()
print(f"设备 {device}", flush=True)

for batch in (8, 16, 24, 32):
    torch.manual_seed(0)
    config = AnimaConfig(
        layout=layout,
        d_model=768,
        n_layer=12,
        n_head=12,
        ffn_ratio=4.0,
        deepembed=True,
        chunk=48,
        grad_checkpoint=True,
        rosa=True,
        dea_layers=tuple(range(12)),
    )
    model = AnimaLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    length = 1050
    inputs = torch.randint(0, layout.vocab_size, (batch, length), device=device)
    targets = torch.randint(0, layout.vocab_size, (batch, length), device=device)
    try:
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inputs, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        steps = 5
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inputs, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(
            f"批 {batch}: {((time.time() - started) / steps):.2f} s/步，"
            f"峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB，"
            f"token/s {batch * length * steps / (time.time() - started):.0f}",
            flush=True,
        )
    except torch.OutOfMemoryError:
        print(f"批 {batch}: 显存不足", flush=True)
    del model, optimizer, inputs, targets
    torch.cuda.empty_cache()
