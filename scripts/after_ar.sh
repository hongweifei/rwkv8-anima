#!/usr/bin/env bash
# 主干训练退出后自动采样，避免训练结束无人接着跑。
set -uo pipefail

cd "$(dirname "$0")/.."
LOG=out/after-ar.log

echo "等待主干训练 $(date +%H:%M)"
while pgrep -f "anima train-ar" > /dev/null; do sleep 120; done
echo "主干已退出 $(date +%H:%M)"

ls -lh out/ar/best.pt out/ar/last.pt

for preset in "1girl, solo, smile" "1boy, solo, upper body" "landscape, scenery, no humans"; do
    slug=$(echo "$preset" | tr -d ' ,' | cut -c1-12)
    echo "采样 $preset"
    ./.venv/bin/anima sample \
        --checkpoint out/ar/best.pt \
        --vq-checkpoint out/vq-256-3s/best.pt \
        --prompt "$preset" \
        --grid 32x32 --num 4 \
        --output "out/ar256-${slug}.png" 2>&1 | tail -2
done

echo "完成 $(date +%H:%M)"
