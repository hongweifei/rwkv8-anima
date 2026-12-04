"""矢量量化自编码器：把动漫图压缩为离散码网格。

压缩倍率与码本大小由配置决定，结构为全卷积，支持任意比例的输入。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, channels)


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = _norm(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)
        self.res = ResBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.conv(x))


class Upsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.res = ResBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.res(self.conv(x))


class VectorQuantizer(nn.Module):
    """余弦相似度量化：编码器输出与码本向量都归一到单位球面后取最近邻。

    不做归一化时编码器输出的幅值无约束，MSE 形式的码本损失会在训练初期被放大，
    码本跟不上导致困惑度塌缩，这里用单位球面把两者幅值固定。

    大码本下最近邻搜索按查询分块计算，避免一次生成 (查询数 × 码本大小) 的距离矩阵。
    码本按指数移动平均更新：每批统计各码字的样本数与归一化向量之和，并入累积量后
    归一化回球面。梯度回传只走编码器一侧的承诺项。累积样本数低于阈值的码字
    用当前批的编码器输出重置，防止少量码字吃掉全部流量、困惑度停在个位数。
    """

    def __init__(
        self,
        codebook_size: int,
        dim: int,
        beta: float = 0.25,
        restart_threshold: float = 0.0,
        ema_decay: float = 0.99,
        search_chunk: int = 2048,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.restart_threshold = restart_threshold
        self.ema_decay = ema_decay
        self.search_chunk = search_chunk
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.normal_(self.codebook.weight)
        with torch.no_grad():
            self.codebook.weight.copy_(F.normalize(self.codebook.weight, dim=-1))
        # 累积量只用于训练中的码本更新，不进入状态字典：推理不需要它，
        # 续训时从零重新累积，一步之内即可覆盖到当前分布
        self.register_buffer("ema_count", torch.zeros(codebook_size), persistent=False)
        self.register_buffer("ema_weight", torch.zeros(codebook_size, dim), persistent=False)

    def nearest(self, flat: torch.Tensor) -> torch.Tensor:
        """单位球面上的最近码字索引，flat 形状 (查询数, 维)。"""
        weight = F.normalize(self.codebook.weight, dim=-1)
        indices = [
            (2.0 - 2.0 * chunk @ weight.t()).argmin(dim=1)
            for chunk in flat.split(self.search_chunk)
        ]
        return torch.cat(indices)

    @torch.no_grad()
    def _update_codebook(self, flat: torch.Tensor, indices: torch.Tensor) -> int:
        """按本批统计更新累积量，重算球面码本，并返回被重置的死码数量。"""
        size = self.codebook.weight.shape[0]
        counts = torch.bincount(indices, minlength=size).to(flat.dtype)
        weight_sum = torch.zeros_like(self.ema_weight)
        weight_sum.index_add_(0, indices, flat)
        keep = self.ema_decay
        self.ema_count.mul_(keep).add_(counts, alpha=1.0 - keep)
        self.ema_weight.mul_(keep).add_(weight_sum, alpha=1.0 - keep)

        restarted = 0
        total = self.ema_count.sum()
        if self.restart_threshold > 0 and float(total) > 0:
            dead = self.ema_count / total < self.restart_threshold / size
            restarted = int(dead.sum())
            if restarted > 0:
                picked = flat[torch.randint(flat.shape[0], (restarted,), device=flat.device)]
                self.ema_count[dead] = 1.0
                self.ema_weight[dead] = picked

        live = self.ema_count > 0
        # 累积均值偏离单位球面，归一化回球面再写回；直接写底层数据，不干预计算图
        self.codebook.weight.data[live] = F.normalize(
            self.ema_weight[live] / self.ema_count[live].unsqueeze(1), dim=-1
        )
        return restarted

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, height, width = z.shape
        # 距离计算用 float32，避免半精度下码本匹配被舍入误差带偏
        z = z.float()
        flat = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, channels), dim=-1)
        indices = self.nearest(flat)
        if self.training:
            self._update_codebook(flat, indices)
        weight = F.normalize(self.codebook.weight, dim=-1)
        quantized = weight[indices]

        # 码本由移动平均维护，梯度只经承诺项回到编码器
        commit_loss = F.mse_loss(flat, quantized.detach())
        straight_through = flat + (quantized - flat).detach()

        usage = torch.bincount(indices, minlength=weight.shape[0]).float()
        probs = usage / usage.sum().clamp(min=1)
        perplexity = torch.exp(-torch.where(probs > 0, probs * torch.log(probs.clamp(min=1e-10)), probs).sum())

        z_q = straight_through.view(batch, height, width, channels).permute(0, 3, 1, 2)
        return z_q, indices.view(batch, height, width), self.beta * commit_loss, perplexity

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        quantized = F.normalize(self.codebook(indices), dim=-1)
        return quantized.permute(0, 3, 1, 2).contiguous()


class VQVAE(nn.Module):
    """全卷积结构，对输入长宽无固定要求，只需为压缩倍率的整数倍。

    ``downsample`` 决定压缩倍率，图像被压缩为 ``(H//downsample, W//downsample)`` 的码网格。
    """

    def __init__(
        self,
        downsample: int = 8,
        base_channels: int = 64,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        latent_dim: int = 256,
        codebook_size: int = 1024,
        restart_threshold: float = 0.0,
        ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        steps = int(math.log2(downsample))
        if 2**steps != downsample:
            raise ValueError(f"downsample={downsample} 必须为 2 的幂")

        self.downsample = downsample
        self.latent_dim = latent_dim

        encoder_channels = [base_channels]
        for i in range(steps - 1):
            encoder_channels.append(base_channels * channel_multipliers[min(i, len(channel_multipliers) - 1)])

        encoder: list[nn.Module] = [nn.Conv2d(3, encoder_channels[0], 4, stride=2, padding=1)]
        for i in range(1, steps):
            encoder.append(Downsample(encoder_channels[i - 1], encoder_channels[i]))
        encoder += [ResBlock(encoder_channels[-1]), ResBlock(encoder_channels[-1]), _norm(encoder_channels[-1])]
        encoder.append(nn.Conv2d(encoder_channels[-1], latent_dim, 1))
        self.encoder = nn.Sequential(*encoder)

        decoder_channels = list(reversed(encoder_channels))
        decoder: list[nn.Module] = [
            nn.Conv2d(latent_dim, decoder_channels[0], 1),
            ResBlock(decoder_channels[0]),
        ]
        # 编码侧共 steps 次下采样，解码侧需要同样次数的上采样才能回到原分辨率
        channels = decoder_channels[0]
        for i in range(1, steps + 1):
            target = decoder_channels[i] if i < len(decoder_channels) else decoder_channels[-1]
            decoder.append(Upsample(channels, target))
            channels = target
        decoder += [_norm(channels), nn.Conv2d(channels, 3, 3, padding=1)]
        self.decoder = nn.Sequential(*decoder)

        self.quantizer = VectorQuantizer(
            codebook_size, latent_dim, restart_threshold=restart_threshold, ema_decay=ema_decay
        )

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.quantizer(self.encoder(images))

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z_q))

    def decode_from_codes(self, codes: torch.Tensor, grid: tuple[int, int] | None = None) -> torch.Tensor:
        if codes.dim() == 2:
            if grid is None:
                side = int(math.isqrt(codes.shape[1]))
                grid = (side, side)
            codes = codes.view(codes.shape[0], grid[0], grid[1])
        return self.decode(self.quantizer.lookup(codes))

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        z_q, codes, vq_loss, perplexity = self.encode(images)
        reconstruction = self.decode(z_q)
        recon_loss = F.l1_loss(reconstruction, images)
        return {
            "reconstruction": reconstruction,
            "codes": codes,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss,
            "loss": recon_loss + vq_loss,
            "perplexity": perplexity,
        }
