"""半段续写探针：用真实码的前一半当前缀，看主干能否补完后一半。

输出三格：原图、量化器重建、续写结果。续写接近重建，说明局部生成能力已在，
问题只在长程；续写也是色块，说明局部生成尚未形成。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from anima.data import DEFAULT_BUCKETS, AnimeImageDataset, CodeDataset, load_tag_vocab, make_buckets
from anima.device import resolve_device
from anima.sample import load_ar, load_vq
from anima.visual import save_image_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ar", type=Path, default=Path("out/ar/best.pt"))
    parser.add_argument("--vq", type=Path, default=Path("out/vq-256-3s/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--grid", default="32x32", help="取该网格下的样本，格式 高x宽")
    parser.add_argument("--ratio", type=float, default=0.5, help="作为前缀的真实码占比")
    parser.add_argument("--output", type=Path, default=Path("out/prefix-probe.png"))
    args = parser.parse_args()

    device = resolve_device()
    model, state = load_ar(args.ar, device)
    vq = load_vq(args.vq, device)
    layout = model.cfg.layout

    vocab = load_tag_vocab(args.data)
    dataset = CodeDataset(args.data, layout, vocab, max_tags=state["max_tags"])
    grid = tuple(int(value) for value in args.grid.split("x"))
    index = next(i for i, item in enumerate(dataset.assignments) if item == grid)

    sample = dataset[index]
    base = sample["input_ids"][: dataset.prefix_len].unsqueeze(0).to(device)
    start, stop = int(dataset.offsets[index]), int(dataset.offsets[index + 1])
    codes = torch.from_numpy(dataset.codes[start:stop].astype("int64"))

    split = int(len(codes) * args.ratio)
    prefix = torch.cat([base, codes[:split].unsqueeze(0).to(device)], dim=1)
    generator = torch.Generator(device="cpu").manual_seed(0)
    rows = model.generate_batch(
        prefix,
        len(codes) - split + 1,
        1.0,
        64,
        generator,
        {layout.img_end, layout.eos},
        set(range(layout.n_image)) | {layout.img_end, layout.eos},
    )
    produced = [token for token in rows[0] if layout.is_code(token)][: len(codes) - split]
    if len(produced) < len(codes) - split:
        produced += [produced[-1]] * (len(codes) - split - len(produced))
    continued = torch.cat([codes[:split], torch.tensor(produced, dtype=torch.long)])

    buckets = make_buckets(DEFAULT_BUCKETS, vq.downsample)
    pixels = AnimeImageDataset(args.data, buckets)[index].unsqueeze(0).to(device)

    with torch.no_grad():
        rebuilt = vq.decode_from_codes(codes.unsqueeze(0).to(device), grid)
        resumed = vq.decode_from_codes(continued.unsqueeze(0).to(device), grid)

    save_image_grid(torch.cat([pixels, rebuilt, resumed]), args.output, columns=3)
    print(f"第 {index} 号样本，前缀 {split}/{len(codes)} 个码，已写入 {args.output}")


if __name__ == "__main__":
    main()
