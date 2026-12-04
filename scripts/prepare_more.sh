#!/usr/bin/env bash
# 依次整理新增的 Danbooru 分片，全部完成后重建标签词表。
set -uo pipefail

cd "$(dirname "$0")/.."
PY=./.venv/bin/anima
PARQUET=data/meta/danbooru2026-posts.parquet

for shard in 0003 0004 0005 0006 0007 0008 0009 0010 0011 0012 0013 0014; do
    archive="data/raw/data-${shard}.tar"
    if [ ! -f "$archive" ]; then
        echo "缺少 ${archive}，跳过"
        continue
    fi
    echo "== 整理 ${shard} $(date +%H:%M)"
    $PY prepare "$archive" --out data/dataset --parquet "$PARQUET" \
        --long-side 576 --min-short-side 288 2>&1 | tail -2
done

echo "样本总数 $(ls data/dataset/images | wc -l)"
./.venv/bin/python - <<'PY'
import json
from pathlib import Path

from anima.data.dataset import build_tag_vocab

root = Path("data/dataset")
build_tag_vocab(root)
print("标签词表", len(json.loads((root / "tag_vocab.json").read_text(encoding="utf-8"))))
PY
echo "完成 $(date +%H:%M)"
