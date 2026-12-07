"""统计全量编码后码本的使用情况，判断旧码本对扩充数据是否覆盖充分。"""

import numpy as np

cache = np.load("data/dataset/codes.npz")
codes = cache["codes"]
counts = np.bincount(codes, minlength=16384)
probs = counts / counts.sum()
used = probs[probs > 0]
perplexity = float(np.exp(-(used * np.log(used)).sum()))

print(f"总码数 {codes.size:,}，唯一码 {int((counts > 0).sum())} / 16384，全量困惑度 {perplexity:.0f}")
print(f"零次码 {int((counts == 0).sum())}，少于 10 次 {int((counts < 10).sum())}，少于 100 次 {int((counts < 100).sum())}")
ordered = np.sort(counts)[::-1]
share = np.cumsum(ordered) / ordered.sum()
for threshold in (0.5, 0.9, 0.99):
    print(f"前 {int((share < threshold).sum()) + 1} 个码覆盖 {threshold:.0%}")
