"""把 Booru 图片分片整理为训练集：保留原始比例、按长边缩放，并写出标签行与词表。

支持两种发布格式：

* 早期 zip 分片：图片与同名 txt 一配一，标签在 txt 内以逗号分隔；
* Danbooru2026 / Gelbooru2026：图片为 tar 内的 `{post_id}.webp`，标签与分级
  单独存放在 posts parquet 里，需按 post_id 关联。

整理阶段不按比例、分辨率、评分或分级丢弃样本，只跳过无法解码的图片。比例差异
在训练阶段由比例桶吸收，见 buckets.py。两种格式共用同一套写出逻辑，重复执行
按 post_id 去重。
"""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .dataset import build_tag_vocab

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
# 过滤的标签
EXCLUDED_TAGS: set[str] = set()
# 发布数据里分级以单字母编码存储
RATING_NAMES = {"g": "general", "s": "sensitive", "q": "questionable", "e": "explicit"}
TAG_COLUMNS = ("tag_string_general", "tag_string_character", "tag_string_copyright")
# 比例超出比例桶覆盖范围（1:4 到 4:1）的图，裁到最近桶后只剩不足六成画面，
# 保留下来只会让主干学到被拉伸的构图，因此整理阶段直接跳过
MAX_ASPECT = 4.0


def _resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    width, height = image.size
    scale = long_side / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if size == (width, height):
        return image
    return image.resize(size, Image.LANCZOS)


def _write_sample(
    images_dir: Path,
    tags_file,
    post_id: str,
    image: Image.Image,
    tags: list[str],
    long_side: int,
) -> bool:
    """写出一张图与一行标签，已存在则跳过。返回是否新增。"""
    target = images_dir / f"{post_id}.jpg"
    if target.exists():
        return False
    # 保留原始比例，只按长边缩放；训练时再按所选比例桶裁切到目标尺寸
    image = _resize_long_side(image, long_side)
    if max(image.size) / min(image.size) > MAX_ASPECT:
        return False
    image.save(target, quality=92)
    record = {"post_id": post_id, "tags": tags, "size": list(image.size)}
    tags_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


def _iter_zip_members(archive: zipfile.ZipFile) -> Iterator[tuple[str, str]]:
    """按图片名配对同目录下的标签文件。"""
    names = {name.lower(): name for name in archive.namelist()}
    for lowered, original in sorted(names.items()):
        stem, dot, extension = lowered.rpartition(".")
        if not dot or f".{extension}" not in IMAGE_EXTENSIONS:
            continue
        tag_name = names.get(f"{stem}.txt")
        if tag_name is not None:
            yield original, tag_name


def prepare_zip_shard(
    zip_path: Path,
    out_root: Path,
    long_side: int = 384,
    limit: int | None = None,
) -> int:
    """解包早期 zip 分片，返回新增样本数。"""
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    tags_path = out_root / "tags.jsonl"

    added = 0
    with zipfile.ZipFile(zip_path) as archive, tags_path.open("a", encoding="utf-8") as tags_file:
        pairs = list(_iter_zip_members(archive))
        for image_name, tag_name in tqdm(pairs, desc=zip_path.name, unit="张"):
            if limit is not None and added >= limit:
                break
            tags = [
                tag.strip() for tag in archive.read(tag_name).decode("utf-8", errors="ignore").split(",") if tag.strip()
            ]
            try:
                with Image.open(io.BytesIO(archive.read(image_name))) as raw:
                    image = raw.convert("RGB")
            except Exception:
                continue
            if _write_sample(images_dir, tags_file, Path(image_name).stem, image, tags, long_side):
                added += 1
    return added


def read_post_tags(
    parquet_path: Path,
    wanted_ids: set[int],
    min_score: int | None = None,
    allowed_ratings: Iterable[str] | None = None,
) -> dict[int, list[str] | None]:
    """按 post_id 从 posts parquet 取出标签。

    逐批流式过滤，只为关心的 id 保留结果，整表不进内存。值为 None 表示该条命中
    排除条件（涉及未成年角色的标签，或调用方显式指定的分级、评分限制），调用方
    据此丢弃；键缺失表示 parquet 里没有这一条。
    """
    import pyarrow.parquet as pq

    allowed = None if allowed_ratings is None else set(allowed_ratings)
    batches = pq.ParquetFile(parquet_path).iter_batches(
        batch_size=65536,
        columns=["id", "rating", "score", *TAG_COLUMNS],
    )
    found: dict[int, list[str] | None] = {}
    for batch in batches:
        ids = batch.column("id").to_numpy()
        keep = np.isin(ids, list(wanted_ids))
        if not keep.any():
            continue
        ratings = batch.column("rating").to_pylist()
        scores = batch.column("score").to_numpy()
        columns = [batch.column(name).to_pylist() for name in TAG_COLUMNS]
        for index in np.flatnonzero(keep):
            post_id = int(ids[index])
            if allowed is not None and RATING_NAMES.get(ratings[index], ratings[index]) not in allowed:
                found[post_id] = None
                continue
            if min_score is not None and scores[index] < min_score:
                found[post_id] = None
                continue
            tags = [tag for column in columns for tag in (column[index] or "").split()]
            found[post_id] = None if not EXCLUDED_TAGS.isdisjoint(tags) else tags
    return found


def prepare_tar_shard(
    tar_path: Path,
    parquet_path: Path,
    out_root: Path,
    long_side: int = 384,
    min_score: int | None = None,
    allowed_ratings: Iterable[str] | None = None,
    limit: int | None = None,
) -> int:
    """解包 Danbooru2026 / Gelbooru2026 的 tar 分片，返回新增样本数。"""
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    tags_path = out_root / "tags.jsonl"

    with tarfile.open(tar_path) as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile() and Path(member.name).suffix.lower() in IMAGE_EXTENSIONS
        ]
    wanted = {int(Path(member.name).stem) for member in members if Path(member.name).stem.isdigit()}
    tags_by_id = read_post_tags(parquet_path, wanted, min_score, allowed_ratings)

    added = 0
    with tarfile.open(tar_path, "r|") as archive, tags_path.open("a", encoding="utf-8") as tags_file:
        for member in tqdm(archive, total=len(members), desc=tar_path.name, unit="张"):
            if limit is not None and added >= limit:
                break
            if not member.isfile():
                continue
            post_id = Path(member.name).stem
            if not post_id.isdigit():
                continue
            # parquet 里没有这一条时按空标签保留，命中排除条件时才丢弃
            tags = tags_by_id.get(int(post_id), [])
            if tags is None:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            try:
                with Image.open(io.BytesIO(handle.read())) as raw:
                    image = raw.convert("RGB")
            except Exception:
                continue
            if _write_sample(images_dir, tags_file, post_id, image, tags, long_side):
                added += 1
    return added


def prepare_source(
    source: Path,
    out_root: Path,
    long_side: int = 384,
    parquet: Path | None = None,
    min_score: int | None = None,
    allowed_ratings: Iterable[str] | None = None,
    limit: int | None = None,
) -> int:
    """按分片格式分派，整理完成后重建标签词表，返回新增样本数。"""
    if source.suffix.lower() == ".tar":
        if parquet is None:
            raise ValueError("tar 分片需要同时提供 posts parquet")
        added = prepare_tar_shard(source, parquet, out_root, long_side, min_score, allowed_ratings, limit)
    else:
        added = prepare_zip_shard(source, out_root, long_side, limit)
    build_tag_vocab(out_root)
    return added
