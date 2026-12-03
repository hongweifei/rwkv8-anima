"""增量推理的实测速度：按实际训练配置建模型，生成 4 张 64×64 码网格。"""

import time

import torch

from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout

device = torch.device("cuda")
layout = TokenLayout(n_image=4096, n_tag=4000)
config = AnimaConfig(
    layout=layout,
    d_model=768,
    n_layer=12,
    n_head=12,
    ffn_ratio=4.0,
    deepembed=True,
    rosa=True,
    dea_layers=tuple(range(12)),
    chunk=48,
    grad_checkpoint=False,
)
model = AnimaLM(config).to(device).eval()

batch = 4
prefix = torch.zeros(batch, 26, dtype=torch.long, device=device)
prefix[:, 0] = layout.bos
prefix[:, -1] = layout.sep

with torch.no_grad():
    model.generate_batch(prefix, 8, temperature=1.0, top_k=8)
    torch.cuda.synchronize()
    started = time.time()
    codes = model.generate_batch(prefix, 64 * 64, temperature=1.0, top_k=8)
    torch.cuda.synchronize()
    elapsed = time.time() - started

print(f"生成 {batch} 张 4096 码：{elapsed:.1f} 秒，单张 {elapsed / batch:.1f} 秒")
print(f"码长 {[len(row) for row in codes]}")
print(f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
