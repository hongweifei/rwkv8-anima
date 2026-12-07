#!/usr/bin/env bash
# 在训练机上执行：补齐 Danbooru2026 分片 → 整理训练集 → 分词器 → 编码 → 主干 → 采样。
# 标签与分级来自 posts parquet，按 post_id 关联；重复执行按 post_id 去重。
set -euo pipefail

cd "$(dirname "$0")/.."
PY=./.venv/bin/python
HF=https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main
PARQUET=data/meta/danbooru2026-posts.parquet

mkdir -p data/meta data/raw out

if [ ! -f "$PARQUET" ]; then
    echo "下载标签 parquet"
    curl -sL --retry 3 --retry-all-errors -C - -o "$PARQUET" "$HF/metadata/posts-snapshot.parquet"
fi

for shard in 0000 0001 0002 0003 0004 0005 0006 0007 0008 0009 0010 0011 0012 0013 0014; do
    archive="data/raw/data-${shard}.tar"
    if [ ! -f "$archive" ]; then
        echo "下载分片 ${shard}"
        curl -sL --retry 3 --retry-all-errors -C - -o "$archive" "$HF/original/data-${shard}.tar"
    fi
    echo "整理分片 ${shard}"
    $PY -m anima.cli prepare "$archive" --out data/dataset --parquet "$PARQUET" \
        --long-side 576 --min-short-side 288
done

echo "样本总数 $(ls data/dataset/images | wc -l)"
./.venv/bin/anima vocab --out data/dataset --min-count 20 --max-size 10000
$PY scripts/pipeline.py --vq-config configs/vq-256-3s.yaml --ar-config configs/ar.yaml
