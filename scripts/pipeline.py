"""按顺序执行：量化器训练 → 离散码编码 → 自回归主干训练 → 采样。

断点存在时自动续训；任一步非零退出即中止，不带着坏权重继续。
用法：python scripts/pipeline.py --vq-config configs/vq-256-3s.yaml --ar-config configs/ar.yaml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from anima.config import load_config

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def run(stage: str, args: list[str], log_name: str) -> None:
    """执行一个阶段，输出同时写入日志与终端。"""
    print(f"== {stage} ==", flush=True)
    log_path = OUT / log_name
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "anima.cli", *args],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        code = process.wait()
    if code != 0:
        raise SystemExit(f"{stage} 失败，退出码 {code}，流水线中止")


def maybe_resume(*parts: str) -> list[str]:
    checkpoint = OUT.joinpath(*parts)
    return ["--resume", str(checkpoint)] if checkpoint.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vq-config", type=Path, default=ROOT / "configs/vq-256-3s.yaml")
    parser.add_argument("--ar-config", type=Path, default=ROOT / "configs/ar.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data/dataset")
    parser.add_argument("--prompt", default="1girl, solo, smile")
    parser.add_argument("--grid", default="32x32", help="采样码网格，格式 高x宽")
    parser.add_argument("--num", type=int, default=12)
    parser.add_argument("--skip-vq", action="store_true", help="复用已有量化器，直接从编码开始")
    options = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    # 权重路径取自配置里的 output，量化器换代时不必改脚本
    vq_out = Path(load_config(options.vq_config)["output"])
    vq_best = vq_out / "best.pt"
    ar_last = OUT / "ar/last.pt"

    if not options.skip_vq:
        run(
            "训练量化器",
            ["train-vq", "--config", str(options.vq_config), *maybe_resume(vq_out, "last.pt")],
            "vq-train.log",
        )
    if not vq_best.exists():
        raise SystemExit(f"缺少量化器权重 {vq_best}")

    run(
        "编码为离散码",
        ["encode", "--checkpoint", str(vq_best), "--data", str(options.data)],
        "encode.log",
    )
    run(
        "训练自回归主干",
        ["train-ar", "--config", str(options.ar_config), *maybe_resume("ar", "last.pt")],
        "ar-train.log",
    )
    run(
        "采样出图",
        [
            "sample",
            "--checkpoint",
            str(ar_last),
            "--vq-checkpoint",
            str(vq_best),
            "--prompt",
            options.prompt,
            "--grid",
            options.grid,
            "--num",
            str(options.num),
            "--output",
            str(OUT / "sample.png"),
        ],
        "sample.log",
    )
    print("流水线完成")


if __name__ == "__main__":
    main()
