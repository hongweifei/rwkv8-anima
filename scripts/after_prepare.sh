#!/usr/bin/env bash
# 等待分片整理结束，随后重建标签词表并全量重编码。
set -uo pipefail

cd "$(dirname "$0")/.."

while pgrep -f 'anima prepare' > /dev/null; do
    sleep 15
done
echo "整理结束 $(date +%H:%M)"

./.venv/bin/anima vocab --out data/dataset --min-count 20 --max-size 10000
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./.venv/bin/anima encode \
    --checkpoint out/vq-256-3s/best.pt --data data/dataset
echo "完成 $(date +%H:%M)"
