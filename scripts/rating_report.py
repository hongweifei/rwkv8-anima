"""按分级统计训练集构成，为数据扩张与条件加权提供依据。

把 tags.jsonl 与 posts parquet 按 post_id 关联，输出四段：分级构成、各分级中关注概念
的出现次数、标签条件被 max_tags 截断时的信息损失、各分级的高频标签。parquet 整表不进内存，
逐批过滤后只保留对应分级。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RATING_NAMES = {"g": "general", "s": "sensitive", "q": "questionable", "e": "explicit"}
RATING_ORDER = ("general", "sensitive", "questionable", "explicit")

# 关注概念：身体部位、行为、构图三类，用于判断某类内容的可用样本量
WATCH_TAGS = (
    "nude", "completely_nude", "nipples", "pussy", "penis", "sex", "cum", "anus",
    "pubic_hair", "topless", "bottomless", "spread_legs", "areolae", "fellatio",
    "vaginal", "anal", "orgasm", "clothed_sex", "cum_in_pussy", "sex_toy",
    "paizuri", "masturbation", "presenting", "erection", "censored",
    "breasts", "large_breasts", "1girl", "1boy", "solo", "hetero",
)


def load_records(root: Path) -> list[dict]:
    with (root / "tags.jsonl").open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ratings_of(parquet: Path, ids: np.ndarray) -> dict[int, str]:
    """流式扫描 posts parquet，取出指定 post_id 的分级。"""
    import pyarrow.parquet as pq

    found: dict[int, str] = {}
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=200_000, columns=["id", "rating"]):
        column = batch.column("id").to_numpy()
        keep = np.isin(column, ids)
        if not keep.any():
            continue
        values = batch.column("rating").to_pylist()
        for index in np.flatnonzero(keep):
            found[int(column[index])] = RATING_NAMES.get(values[index], values[index])
    return found


def scores_of(parquet: Path, ids: np.ndarray) -> Counter:
    """流式扫描 posts parquet，统计指定 post_id 的评分分布。"""
    import pyarrow.parquet as pq

    counts: Counter = Counter()
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=200_000, columns=["id", "score"]):
        column = batch.column("id").to_numpy()
        keep = np.isin(column, ids)
        if not keep.any():
            continue
        values = batch.column("score").to_numpy()
        counts.update(int(values[index]) for index in np.flatnonzero(keep))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--parquet", type=Path, default=Path("data/meta/danbooru2026-posts.parquet"))
    parser.add_argument("--max-tags", type=int, default=40, help="训练时每条序列保留的标签个数")
    args = parser.parse_args()

    records = load_records(args.data)
    vocab = json.loads((args.data / "tag_vocab.json").read_text(encoding="utf-8"))
    rank = {tag: position for position, tag in enumerate(vocab)}
    ids = np.asarray([int(record["post_id"]) for record in records], dtype=np.int64)
    ratings = ratings_of(args.parquet, ids)

    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[ratings.get(int(record["post_id"]), "unknown")].append(record)

    total = len(records)
    print(f"样本总数 {total}，标签词表 {len(vocab)}")

    print("\n分级构成:")
    for name in RATING_ORDER:
        members = groups.get(name, [])
        print(f"  {name:12s} {len(members):8d}  {len(members) / total * 100:5.1f}%")
    missing = total - sum(len(groups.get(name, [])) for name in RATING_ORDER)
    if missing:
        print(f"  未在 parquet 中找到 {missing} 条")

    print("\n各分级中关注概念的出现次数（括号内为该分级占比）:")
    print("概念".ljust(18) + "".join(f"{name:>15s}" for name in RATING_ORDER))
    for tag in WATCH_TAGS:
        row = f"{tag:18s}"
        for name in RATING_ORDER:
            members = groups.get(name, [])
            hits = sum(1 for record in members if tag in record["tags"])
            row += f"{hits:9d}({hits / max(len(members), 1) * 100:4.1f}%)"
        print(row)

    print(f"\n按词表排名截断到 {args.max_tags} 个标签时的丢弃率:")
    for name in RATING_ORDER:
        members = groups.get(name, [])
        kept = dropped = 0
        for record in members:
            ranked = [rank[tag] for tag in record["tags"] if tag in rank]
            kept += min(len(ranked), args.max_tags)
            dropped += max(0, len(ranked) - args.max_tags)
        share = dropped / max(kept + dropped, 1) * 100
        print(f"  {name:12s} 保留 {kept:9d}  丢弃 {dropped:8d}  丢弃率 {share:5.1f}%")

    print("\n各分级的高频标签（前 15）:")
    for name in RATING_ORDER:
        members = groups.get(name, [])
        counts = Counter(tag for record in members for tag in record["tags"] if tag in rank)
        top = "，".join(f"{tag}({count})" for tag, count in counts.most_common(15))
        print(f"  {name}: {top}")

    scores = scores_of(args.parquet, ids)
    print("\n评分分布（前 15）:")
    for score, count in scores.most_common(15):
        print(f"  {score:6d} {count:8d}")


if __name__ == "__main__":
    main()
