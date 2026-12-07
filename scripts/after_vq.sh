#!/bin/bash
# 等第二版分词器训练结束，依次做重建质量体检与共享表对照实验。
set -u
cd /home/cq/work/anima

while pgrep -f "train-vq --config configs/vq-256-large.yaml" > /dev/null; do
  sleep 60
done
echo "=== 分词器训练结束 $(date '+%F %T') ==="

OMP_NUM_THREADS=8 ./.venv/bin/python scripts/vq_report.py \
  --checkpoint out/vq-256b/best.pt --count 8 --threads 8 \
  > out/vq-report-256b.log 2>&1
echo "=== 质量体检结束 $(date '+%F %T') ==="

./.venv/bin/python scripts/embed_attn_probe.py --steps 3000 --layers 4 --batch 8 \
  > out/embed-attn-probe.log 2>&1
echo "=== 对照实验结束 $(date '+%F %T') ==="

nvidia-smi --query-gpu=memory.used --format=csv,noheader
