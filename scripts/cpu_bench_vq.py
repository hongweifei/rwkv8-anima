"""本机量化器训练单步耗时基线：批 4、256×256、与 vq-256-large 同结构。"""

import time

import torch

from anima.vq.rvqvae import RVQVAE

model = RVQVAE(downsample=8, base_channels=160, latent_dim=384, codebook_size=16384)
optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4)
model.train()
images = torch.rand(4, 3, 256, 256) * 2 - 1

for index in range(3):
    started = time.time()
    out = model(images)
    optimizer.zero_grad(set_to_none=True)
    out["loss"].backward()
    optimizer.step()
    print(f"第 {index + 1} 步 {time.time() - started:.2f} 秒，L1 {out['recon_loss'].item():.4f}", flush=True)
