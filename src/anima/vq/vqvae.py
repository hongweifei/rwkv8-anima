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
    """

    def __init__(self, codebook_size: int, dim: int, beta: float = 0.25) -> None:
        super().__init__()
        self.beta = beta
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.normal_(self.codebook.weight)
        with torch.no_grad():
            self.codebook.weight.copy_(F.normalize(self.codebook.weight, dim=-1))

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, height, width = z.shape
        # 距离计算用 float32，避免半精度下码本匹配被舍入误差带偏
        z = z.float()
        flat = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, channels), dim=-1)
        weight = F.normalize(self.codebook.weight, dim=-1)
        distance = 2.0 - 2.0 * flat @ weight.t()
        indices = distance.argmin(dim=1)
        quantized = weight[indices]

        codebook_loss = F.mse_loss(quantized, flat.detach())
        commit_loss = F.mse_loss(flat, quantized.detach())
        straight_through = flat + (quantized - flat).detach()

        usage = F.one_hot(indices, num_classes=weight.shape[0]).sum(dim=0).float()
        probs = usage / usage.sum().clamp(min=1)
        perplexity = torch.exp(-torch.where(probs > 0, probs * torch.log(probs.clamp(min=1e-10)), probs).sum())

        z_q = straight_through.view(batch, height, width, channels).permute(0, 3, 1, 2)
        return z_q, indices.view(batch, height, width), codebook_loss + self.beta * commit_loss, perplexity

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

        self.quantizer = VectorQuantizer(codebook_size, latent_dim)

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
