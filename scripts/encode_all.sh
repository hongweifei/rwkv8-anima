#!/usr/bin/env bash
# 等量化器训练退出后全量重编码，并核对码数、记录数与标签行数一致。
set -uo pipefail

cd "$(dirname "$0")/.."
VQ=out/vq-256-3s

echo "等待量化器 $(date +%H:%M)"
while pgrep -f "anima train-vq" > /dev/null; do sleep 60; done
echo "量化器已退出 $(date +%H:%M)"

ls -l "$VQ/best.pt" "$VQ/last.pt"

./.venv/bin/anima encode --checkpoint "$VQ/best.pt" --data data/dataset 2>&1 | tail -3

./.venv/bin/python - <<'EOF'
import numpy as np
rows = sum(1 for line in open('data/dataset/tags.jsonl', encoding='utf-8') if line.strip())
cache = np.load('data/dataset/codes.npz')
print(f"记录 {rows}，偏移 {len(cache['offsets']) - 1}，码数 {len(cache['codes'])}")
EOF

echo "完成 $(date +%H:%M)"
