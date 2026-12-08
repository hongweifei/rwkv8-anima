"""按比例上限筛掉已整理数据里超出范围的样本，并重建词表。

比例上限由 prepare.MAX_ASPECT 决定，与整理阶段共用同一份口径。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anima.data import build_tag_vocab
from anima.data.prepare import MAX_ASPECT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-raw"))
    parser.add_argument("--apply", action="store_true", help="真的删除，缺省只统计")
    options = parser.parse_args()

    root: Path = options.data
    tags_path = root / "tags.jsonl"
    images_dir = root / "images"

    kept: list[str] = []
    dropped: list[str] = []
    with tags_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            width, height = record["size"]
            if max(width, height) / min(width, height) > MAX_ASPECT:
                dropped.append(record["post_id"])
            else:
                kept.append(line)

    print(f"保留 {len(kept)}，剔除 {len(dropped)}（比例上限 {MAX_ASPECT}）")
    if not options.apply:
        print("未加 --apply，只统计不写入")
        return

    tags_path.write_text("".join(kept), encoding="utf-8")
    for post_id in dropped:
        target = images_dir / f"{post_id}.jpg"
        if target.exists():
            target.unlink()
    vocab = build_tag_vocab(root)
    print(f"已写入，图片 {sum(1 for _ in images_dir.iterdir())} 张，词表 {len(vocab)} 个")


if __name__ == "__main__":
    main()
