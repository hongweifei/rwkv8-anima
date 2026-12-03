"""标签 → 图像采样，生成比例由码网格指定。"""

from __future__ import annotations

from pathlib import Path

import torch

from .device import resolve_device
from .rwkv8 import AnimaConfig, AnimaLM
from .tokens import TokenLayout
from .visual import save_image_grid
from .vq import VQVAE


def load_ar(checkpoint: Path, device: torch.device) -> tuple[AnimaLM, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    layout = TokenLayout(n_image=state["codebook_size"], n_tag=len(vocab))
    arch = AnimaConfig(layout=layout, **state["arch"])
    model = AnimaLM(arch)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def load_vq(checkpoint: Path, device: torch.device) -> VQVAE:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model = VQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def build_prefix(model: AnimaLM, state: dict, prompt: str) -> torch.Tensor:
    layout = model.cfg.layout
    tag_index = {tag: index for index, tag in enumerate(state["vocab"])}
    tags = [tag.strip() for tag in prompt.split(",") if tag.strip()]
    unknown = [tag for tag in tags if tag not in tag_index]
    if unknown:
        print(f"忽略词表外标签: {', '.join(unknown)}")
    known = [tag_index[tag] for tag in tags if tag in tag_index][: state["max_tags"]]

    ids = torch.full((1, 1 + state["max_tags"] + 1), layout.pad, dtype=torch.long)
    ids[0, 0] = layout.bos
    for position, tag_id in enumerate(known):
        ids[0, 1 + position] = layout.tag_id(tag_id)
    ids[0, -1] = layout.sep
    return ids


def sample_images(
    checkpoint: Path,
    vq_checkpoint: Path,
    prompt: str,
    num_images: int = 8,
    temperature: float = 1.0,
    top_k: int = 64,
    seed: int = 0,
    output: Path = Path("out/sample.png"),
    grid: tuple[int, int] = (32, 32),
) -> Path:
    device = resolve_device()
    model, state = load_ar(checkpoint, device)
    vq = load_vq(vq_checkpoint, device)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    prefix = build_prefix(model, state, prompt).to(device)
    code_length = grid[0] * grid[1]
    prefixes = prefix.expand(num_images, -1).contiguous()
    codes = model.generate_batch(prefixes, code_length, temperature, top_k, generator)
    batch = []
    for row in codes:
        if len(row) < code_length:
            row = row + [row[-1] if row else 0] * (code_length - len(row))
        batch.append(torch.tensor(row[:code_length], dtype=torch.long))

    with torch.no_grad():
        images = vq.decode_from_codes(torch.stack(batch).to(device), grid)
    save_image_grid(images, output)
    print(f"已写入 {output}，尺寸 {grid[0] * vq.downsample}×{grid[1] * vq.downsample}")
    return output
