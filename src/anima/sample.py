"""标签 → 图像采样，生成比例由码网格指定，残差级数可截断。"""

from __future__ import annotations

from pathlib import Path

import torch

from .device import resolve_device
from .rwkv8 import AnimaConfig, AnimaLM
from .tokens import TokenLayout
from .visual import save_image_grid
from .vq import RVQVAE, load_weights


def load_ar(checkpoint: Path, device: torch.device) -> tuple[AnimaLM, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    layout = TokenLayout(
        n_image=state["codebook_size"],
        n_tag=len(vocab),
        n_grid=len(state["grids"]),
        n_stage=state.get("n_stages", 1),
    )
    arch = AnimaConfig(layout=layout, **state["arch"])
    model = AnimaLM(arch)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def load_vq(checkpoint: Path, device: torch.device) -> RVQVAE:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model = RVQVAE(
        downsample=config["downsample"],
        base_channels=config["base_channels"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
        n_stages=config.get("n_stages", 1),
        usage_decay=config.get("usage_decay", 0.99),
    )
    load_weights(model, state["model"])
    return model.to(device).eval()


def build_prefix(model: AnimaLM, state: dict, prompt: str, grid_index: int) -> torch.Tensor:
    """按 [BOS, 标签…, SEP, IMG_START, GRID] 拼出采样前缀。"""
    layout = model.cfg.layout
    tag_index = {tag: index for index, tag in enumerate(state["vocab"])}
    tags = [tag.strip() for tag in prompt.split(",") if tag.strip()]
    unknown = [tag for tag in tags if tag not in tag_index]
    if unknown:
        print(f"忽略词表外标签: {', '.join(unknown)}")
    known = [tag_index[tag] for tag in tags if tag in tag_index][: state["max_tags"]]

    ids = torch.full((1, state["max_tags"] + 4), layout.pad, dtype=torch.long)
    ids[0, 0] = layout.bos
    for position, tag_id in enumerate(known):
        ids[0, 1 + position] = layout.tag_id(tag_id)
    ids[0, -3] = layout.sep
    ids[0, -2] = layout.img_start
    ids[0, -1] = layout.grid_id(grid_index)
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
    stages: int | None = None,
) -> Path:
    device = resolve_device()
    model, state = load_ar(checkpoint, device)
    vq = load_vq(vq_checkpoint, device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    layout = model.cfg.layout

    grids = [tuple(int(value) for value in item) for item in state["grids"]]
    if tuple(grid) not in grids:
        raise ValueError(f"比例桶 {tuple(grid)} 不在训练时的网格列表 {grids} 中")
    prefix = build_prefix(model, state, prompt, grids.index(tuple(grid))).to(device)
    code_length = grid[0] * grid[1]
    n_stages = layout.n_stage if stages is None else max(1, min(stages, layout.n_stage))
    prefixes = prefix.expand(num_images, -1).contiguous()

    stop = {layout.img_end, layout.eos}
    level_ids = {layout.level_id(index): index for index in range(n_stages)}
    allow = set(range(layout.n_image)) | stop | set(level_ids)
    length = n_stages * (code_length + 1) + 1
    rows = model.generate_batch(prefixes, length, temperature, top_k, generator, stop, allow)

    collected: list[list[list[int]]] = []
    for row in rows:
        stages_codes = [[] for _ in range(n_stages)]
        active = -1
        for token in row:
            if token in level_ids:
                active = level_ids[token]
                continue
            if token in stop:
                break
            if active >= 0 and layout.is_code(token) and len(stages_codes[active]) < code_length:
                stages_codes[active].append(token)
        for stage, codes in enumerate(stages_codes):
            if len(codes) < code_length:
                filler = codes[-1] if codes else 0
                stages_codes[stage] = codes + [filler] * (code_length - len(codes))
        collected.append(stages_codes)

    tensor = torch.tensor(collected, dtype=torch.long).permute(1, 0, 2)
    tensor = tensor.view(n_stages, num_images, grid[0], grid[1])
    with torch.no_grad():
        images = vq.decode_from_codes(tensor.to(device))
    save_image_grid(images, output)
    print(f"已写入 {output}，尺寸 {grid[0] * vq.downsample}×{grid[1] * vq.downsample}，级数 {n_stages}")
    return output
