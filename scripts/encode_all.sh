#!/usr/bin/env bash
# 等分词器训练退出后全量重编码，并核对码数、记录数与标签行数一致。
set -uo pipefail

cd "$(dirname "$0")/.."

echo "等待分词器 $(date +%H:%M)"
while pgrep -f "anima train-vq" > /dev/null; do sleep 60; done
echo "分词器已退出 $(date +%H:%M)"

ls -l out/vq/best.pt out/vq/last.pt

./.venv/bin/anima encode --checkpoint out/vq/best.pt --data data/dataset 2>&1 | tail -3

./.venv/bin/python - <<'EOF'
import numpy as np
rows = sum(1 for line in open('data/dataset/tags.jsonl', encoding='utf-8') if line.strip())
cache = np.load('data/dataset/codes.npz')
print(f"记录 {rows}，偏移 {len(cache['offsets']) - 1}，码数 {len(cache['codes'])}")
EOF

echo "完成 $(date +%H:%M)"
