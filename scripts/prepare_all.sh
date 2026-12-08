#!/usr/bin/env bash
# 并行整理全部分片：每个分片一个子进程，按 CPU 核数分批推进。
# 分片之间互不依赖，重复执行按 post_id 去重，中断后重跑只会补齐缺失。
set -uo pipefail

cd "$(dirname "$0")/.."
PARQUET=data/meta/danbooru2026-posts.parquet
OUT=data/dataset-raw
JOBS=${JOBS:-12}
LOG=out/prepare.log

mkdir -p "$OUT" out
: > "$LOG"

shards=(data/raw/data-*.tar)
total=${#shards[@]}
echo "共 $total 个分片，并行度 $JOBS，开始 $(date +%H:%M)" | tee -a "$LOG"

running=0
failed=0
for shard in "${shards[@]}"; do
    name=$(basename "$shard" .tar)
    ./.venv/bin/python -m anima.cli prepare "$shard" \
        --out "$OUT" --parquet "$PARQUET" --long-side 576 \
        > "out/prepare-${name}.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then
        wait -n || failed=$((failed + 1))
        running=$((running - 1))
    fi
done
wait
echo "分片处理结束 $(date +%H:%M)，失败批次 $failed" | tee -a "$LOG"

echo "样本数 $(ls "$OUT/images" | wc -l)" | tee -a "$LOG"
echo "标签行 $(wc -l < "$OUT/tags.jsonl")" | tee -a "$LOG"
./.venv/bin/anima vocab --out "$OUT" --min-count 20 --max-size 10000 2>&1 | tee -a "$LOG"
echo "完成 $(date +%H:%M)" | tee -a "$LOG"
