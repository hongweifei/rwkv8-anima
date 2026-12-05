#!/usr/bin/env bash
# 从 15 万扩到 30 万：补齐 Danbooru2026 分片并逐片整理，最后重建标签词表。
# 与主干训练并行执行，整理只占 CPU 与磁盘。
set -uo pipefail

cd "$(dirname "$0")/.."
PY=./.venv/bin/anima
HF=https://hf-mirror.com/datasets/nyanko-devs/danbooru2026/resolve/main
PARQUET=data/meta/danbooru2026-posts.parquet

for shard in 0015 0016 0017 0018 0019 0020 0021 0022 0023 0024 0025 0026 0027 0028 0029 0030; do
    archive="data/raw/data-${shard}.tar"
    if [ ! -f "$archive" ]; then
        echo "下载分片 ${shard} $(date +%H:%M)"
        curl -sL --retry 3 --retry-all-errors -C - -o "$archive" "$HF/original/data-${shard}.tar"
    fi
    echo "整理分片 ${shard} $(date +%H:%M)"
    $PY prepare "$archive" --out data/dataset --parquet "$PARQUET" \
        --long-side 576 --min-short-side 288 2>&1 | tail -1
done

echo "样本总数 $(ls data/dataset/images | wc -l) $(date +%H:%M)"
$PY vocab --out data/dataset --min-count 20 --max-size 10000
echo "词表完成 $(date +%H:%M)"
