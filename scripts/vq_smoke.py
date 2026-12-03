"""量化器修正后的收敛冒烟：128px、300 步，观察损失与码本困惑度走向。"""

import torch
from torch.utils.data import DataLoader

from anima.data import AnimeImageDataset, BucketBatchSampler, make_buckets
from anima.vq import VQVAE

device = torch.device("cuda")
buckets = make_buckets([[16, 16], [12, 16]], 8)
dataset = AnimeImageDataset("data/dataset", buckets)
sampler = BucketBatchSampler(dataset.assignments, 8, shuffle=True, drop_last=True)
loader = DataLoader(dataset, batch_sampler=sampler, num_workers=8)

model = VQVAE(downsample=8, base_channels=128, latent_dim=256, codebook_size=4096).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.5, 0.9), weight_decay=0.0)

step = 0
for images in loader:
    images = images.to(device, non_blocking=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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
    if step >= 300:
        break
