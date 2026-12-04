#!/usr/bin/env bash
# 等正在跑的训练全部结束后，用最后一轮权重续训指定轮数。
# 只有四轮真正跑完才续训，异常退出时保持停机，避免在错误状态上叠加训练。
# 用法：resume_after.sh <追加轮数> <日志路径>
set -uo pipefail
cd /home/cq/work/anima

rounds=$1
log=$2

while pgrep -f '\.venv/bin/anima train-ar' > /dev/null; do
  sleep 60
done

# 等显卡回收显存，避免与退出中的进程抢显存
sleep 30

last_epoch=$(./.venv/bin/python -c "
import torch
state = torch.load('out/ar/last.pt', map_location='cpu', weights_only=False)
print(state['epoch'])
" 2>/dev/null)

if [ "${last_epoch:-unknown}" != "3" ]; then
  printf '最后一轮记录为 %s，未跑满四轮，不续训\n' "${last_epoch:-unknown}" > "$log"
  exit 1
fi

./.venv/bin/anima train-ar \
  --config configs/ar.yaml \
  --resume out/ar/last.pt \
  --weights-only \
  --epochs "$rounds" > "$log" 2>&1
