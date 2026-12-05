#!/usr/bin/env bash
# 数据扩张完成后接力：等主干第 4 轮跑完 → 用 30 万张重训分词器 → 重编码，然后停下等人工确认。
set -uo pipefail

cd "$(dirname "$0")/.."
LOG=out/after-expand.log

echo "等待数据扩张结束 $(date +%H:%M)"
while pgrep -f "bash scripts/expand.sh" > /dev/null; do sleep 60; done
echo "数据扩张结束，样本 $(ls data/dataset/images | wc -l) $(date +%H:%M)"

echo "等待主干第 4 轮结束 $(date +%H:%M)"
while pgrep -f "anima train-ar" > /dev/null; do sleep 60; done
echo "主干训练已退出 $(date +%H:%M)"

echo "重训分词器 $(date +%H:%M)"
./.venv/bin/anima train-vq --config configs/vq.yaml 2>&1 | tail -40

echo "重编码全量 $(date +%H:%M)"
./.venv/bin/anima encode --config configs/vq.yaml --checkpoint out/vq/best.pt --data data/dataset 2>&1 | tail -5

echo "完成 $(date +%H:%M)"
