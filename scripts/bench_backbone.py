"""实测主干的参数量、步时与峰值显存。

用法：python scripts/bench_backbone.py [标签数] [批大小] [序列长度] [维数] [层数] [头数]
"""

import sys
import time

import torch

from anima.device import resolve_device
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout

n_tag = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
length = int(sys.argv[3]) if len(sys.argv) > 3 else 1050
d_model = int(sys.argv[4]) if len(sys.argv) > 4 else 768
n_layer = int(sys.argv[5]) if len(sys.argv) > 5 else 12
n_head = int(sys.argv[6]) if len(sys.argv) > 6 else 12

layout = TokenLayout(n_image=16384, n_tag=n_tag, n_grid=4)
device = resolve_device()

torch.manual_seed(0)
config = AnimaConfig(
    layout=layout,
    d_model=d_model,
    n_layer=n_layer,
    n_head=n_head,
    ffn_ratio=4.0,
    deepembed=True,
    chunk=48,
    grad_checkpoint=True,
    rosa=True,
    embed_attn_layers=tuple(range(n_layer)),
)
model = AnimaLM(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
inputs = torch.randint(0, layout.vocab_size, (batch, length), device=device)
targets = torch.randint(0, layout.vocab_size, (batch, length), device=device)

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
elapsed = time.time() - started
print(
    f"标签 {n_tag}，词表 {layout.vocab_size}，参数 {model.parameter_count() / 1e6:.1f}M，"
    f"维 {d_model}，层 {n_layer}，批 {batch}，长 {length}：{elapsed / steps:.2f} s/步，"
    f"峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB，"
    f"token/s {batch * length * steps / elapsed:.0f}"
)
