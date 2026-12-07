"""命令行入口。"""

from __future__ import annotations

from pathlib import Path

import typer

from .data import DEFAULT_RATINGS, build_tag_vocab, load_tag_vocab, prepare_source
from .encode import encode_dataset as run_encode
from .sample import sample_images
from .train_ar import train_ar
from .train_vq import train_vq

app = typer.Typer(help="RWKV-8 离散图像自回归动漫生成模型", no_args_is_help=True)


@app.command()
def prepare(
    source: Path = typer.Argument(..., help="分片路径（zip 或 tar）"),
    out: Path = typer.Option(Path("data/dataset"), help="输出目录"),
    long_side: int = typer.Option(576, help="按长边缩放的像素尺寸，保留原始比例"),
    min_short_side: int = typer.Option(288, help="最短边下限，低于该值的图丢弃"),
    parquet: Path | None = typer.Option(None, exists=True, help="tar 分片对应的 posts parquet"),
    min_score: int = typer.Option(0, help="tar 分片的最低评分"),
    ratings: str = typer.Option(",".join(DEFAULT_RATINGS), help="tar 分片保留的分级，逗号分隔"),
    limit: int = typer.Option(0, help="最多新增张数，0 表示不限制"),
) -> None:
    """把分片整理为保留比例的图片与标签行。"""
    added = prepare_source(
        source,
        out,
        long_side=long_side,
        parquet=parquet,
        min_score=min_score,
        allowed_ratings=tuple(item.strip() for item in ratings.split(",") if item.strip()),
        min_short_side=min_short_side,
        limit=limit or None,
    )
    vocab = load_tag_vocab(out)
    typer.echo(f"新增 {added} 张，标签词表 {len(vocab)} 个，写入 {out}")


@app.command()
def vocab(
    out: Path = typer.Option(Path("data/dataset"), help="数据集目录"),
    min_count: int = typer.Option(20, help="标签进词表的最低出现次数"),
    max_size: int = typer.Option(8000, help="词表最多保留的标签数"),
) -> None:
    """按出现频次重建标签词表。"""
    tags = build_tag_vocab(out, min_count=min_count, max_size=max_size)
    typer.echo(f"标签词表 {len(tags)} 个，写入 {out / 'tag_vocab.json'}")


@app.command("train-vq")
def train_vq_command(
    config: Path = typer.Option(..., exists=True, help="量化器训练配置"),
    resume: Path | None = typer.Option(None, exists=True, help="断点续训"),
) -> None:
    """训练残差向量量化自编码器。"""
    train_vq(config, resume)


@app.command()
def encode(
    checkpoint: Path = typer.Option(..., exists=True, help="量化器权重"),
    data: Path = typer.Option(Path("data/dataset"), help="数据集目录"),
) -> None:
    """全量编码为 codes.npz。"""
    run_encode(checkpoint, data)


@app.command("train-ar")
def train_ar_command(
    config: Path = typer.Option(..., exists=True, help="自回归训练配置"),
    resume: Path | None = typer.Option(None, exists=True, help="断点续训"),
    weights_only: bool = typer.Option(False, help="只载入权重，优化器与调度重新开始"),
    epochs: int | None = typer.Option(None, min=1, help="覆盖配置中的轮数"),
) -> None:
    """训练 RWKV-8 自回归主干。"""
    train_ar(config, resume, weights_only, epochs)


@app.command()
def sample(
    checkpoint: Path = typer.Option(..., exists=True, help="自回归权重"),
    vq_checkpoint: Path = typer.Option(..., exists=True, help="量化器权重"),
    prompt: str = typer.Option("1girl, solo, smile", help="逗号分隔的标签"),
    num: int = typer.Option(8, help="生成张数"),
    temperature: float = typer.Option(1.0, help="采样温度"),
    top_k: int = typer.Option(64, help="截断采样范围"),
    seed: int = typer.Option(0, help="随机种子"),
    output: Path = typer.Option(Path("out/sample.png"), help="输出图片"),
    grid: str = typer.Option("32x32", help="生成码网格，格式 高x宽"),
    stages: int | None = typer.Option(None, min=1, help="使用的残差级数，默认全部"),
) -> None:
    """按标签生成图像。"""
    height, _, width = grid.partition("x")
    sample_images(
        checkpoint,
        vq_checkpoint,
        prompt,
        num,
        temperature,
        top_k,
        seed,
        output,
        (int(height), int(width)),
        stages,
    )


if __name__ == "__main__":
    app()
