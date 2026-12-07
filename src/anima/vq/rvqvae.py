"""残差向量量化自编码器：把动漫图压缩为分层离散码网格。

结构为全卷积，压缩倍率与码本大小由配置决定，支持任意比例的输入。与原始 VQ-VAE 的
差别在于码本匹配取余弦相似度、码字幅值单独学习、多级码本逐级编码残差。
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
    """最近邻量化：编码器输出与码本向量按欧氏距离匹配。

    编码器输出在上一层已投到单位球面，各位置与码字的量级一致，距离比较不会被幅值
    差异主导。码本向量本身带幅值，匹配时由距离自动选出合适的幅值，残差量化因此能够
    逐级严格减小。

    大码本下最近邻搜索按查询分块计算，避免一次生成 (查询数 × 码本大小) 的距离矩阵。

    码本按指数移动平均更新为命中样本的质心，不参与梯度。梯度更新会让码本与承诺项
    互拉：承诺项把编码器输出拉向已有码字，码本又被拉向这些输出，几步之内所有位置
    挤到同一个码字上，困惑度掉到 1。质心更新没有这个回路，码本始终是当前分配的
    最小二乘解。

    训练时另统计每个码字的指数滑动使用率，把低于阈值的死码用当前批的编码器输出
    重置，防止少量码字吃掉全部流量。
    """

    def __init__(
        self,
        codebook_size: int,
        dim: int,
        beta: float = 0.25,
        restart_threshold: float = 0.0,
        usage_decay: float = 0.99,
        search_chunk: int = 2048,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.restart_threshold = restart_threshold
        self.usage_decay = usage_decay
        self.search_chunk = search_chunk
        self.codebook = nn.Embedding(codebook_size, dim)
        with torch.no_grad():
            self.codebook.weight.copy_(F.normalize(torch.randn(codebook_size, dim), dim=-1))
        # 质心累加量与命中计数，属于训练期状态，与码本一起进状态字典
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("cluster_sum", torch.zeros(codebook_size, dim))
        # 使用率只用于训练中的死码判定，推理不需要，续训时从零重新累积
        self.register_buffer("usage", torch.zeros(codebook_size), persistent=False)

    def nearest(self, flat: torch.Tensor) -> torch.Tensor:
        """欧氏距离下的最近码字索引，flat 形状 (查询数, 维)。"""
        weight = self.codebook.weight
        # 查询向量自身的模长对所有码字相同，比较时只需 -2z·e + ||e||²
        penalty = weight.pow(2).sum(dim=-1)
        indices = [
            (chunk @ weight.t() * -2.0 + penalty).argmin(dim=1)
            for chunk in flat.split(self.search_chunk)
        ]
        return torch.cat(indices)

    @torch.no_grad()
    def _track_usage(self, counts: torch.Tensor) -> None:
        """按本批分布更新码字使用率。"""
        self.usage.mul_(self.usage_decay).add_(
            (1.0 - self.usage_decay) * counts / counts.sum().clamp(min=1)
        )

    @torch.no_grad()
    def _update_centroids(self, flat: torch.Tensor, indices: torch.Tensor) -> None:
        """把码本更新为命中样本的指数滑动质心。

        按索引累加而非展开独热矩阵：位置数乘以码本大小的张量在大码本下会占几 GB。
        """
        size = self.codebook.weight.shape[0]
        counts = torch.bincount(indices, minlength=size).to(flat.dtype)
        sums = torch.zeros(size, flat.shape[1], dtype=flat.dtype, device=flat.device)
        sums.index_add_(0, indices, flat)
        self.cluster_size.mul_(self.usage_decay).add_(counts, alpha=1.0 - self.usage_decay)
        self.cluster_sum.mul_(self.usage_decay).add_(sums, alpha=1.0 - self.usage_decay)
        # 未被命中的码字累加量为零，直接相除会把它归零而永久失效，因此只更新命中过的
        totals = self.cluster_size + 1e-5
        updated = self.cluster_sum / totals.unsqueeze(1)
        alive = self.cluster_size > 1e-6
        self.codebook.weight.data[alive] = updated[alive]

    @torch.no_grad()
    def _restart_dead_codes(self, flat: torch.Tensor) -> int:
        """把使用率低于 1/码本大小 的码字重置为当前批的编码器输出。"""
        size = self.codebook.weight.shape[0]
        dead = self.usage < self.restart_threshold / size
        if not bool(dead.any()):
            return 0
        picked = torch.randint(flat.shape[0], (int(dead.sum()),), device=flat.device)
        # 直接写底层数据，避免在反向前的工作里改动参与计算图的参数
        self.codebook.weight.data[dead] = flat[picked]
        self.cluster_sum[dead] = 0.0
        self.cluster_size[dead] = 1e-5
        self.usage[dead] = 0.0
        return int(dead.sum())

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, height, width = z.shape
        # 距离计算用 float32，避免半精度下码本匹配被舍入误差带偏
        raw = z.float().permute(0, 2, 3, 1).reshape(-1, channels)
        indices = self.nearest(raw)
        quantized = self.codebook.weight.detach()[indices]

        commit_loss = F.mse_loss(raw, quantized)
        straight_through = quantized + (raw - quantized).detach()

        size = self.codebook.weight.shape[0]
        histogram = torch.bincount(indices, minlength=size).float()
        probs = histogram / histogram.sum().clamp(min=1)
        perplexity = torch.exp(-torch.where(probs > 0, probs * torch.log(probs.clamp(min=1e-10)), probs).sum())

        if self.training:
            self._track_usage(histogram)
            self._update_centroids(raw, indices)
            if self.restart_threshold > 0:
                self._restart_dead_codes(raw)

        z_q = straight_through.view(batch, height, width, channels).permute(0, 3, 1, 2)
        return z_q, indices.view(batch, height, width), self.beta * commit_loss, perplexity

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.codebook(indices).permute(0, 3, 1, 2).contiguous()


class RVQVAE(nn.Module):
    """残差向量量化自编码器，全卷积，对输入长宽无固定要求，只需为压缩倍率的整数倍。

    ``downsample`` 决定压缩倍率，图像被压缩为 ``(H//downsample, W//downsample)`` 的码网格。
    ``n_stages`` 决定残差级数，各级各持一张码本；取 1 时退化为单级量化。
    """

    def __init__(
        self,
        downsample: int = 8,
        base_channels: int = 64,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        latent_dim: int = 256,
        codebook_size: int = 1024,
        n_stages: int = 1,
        beta: float = 0.25,
        restart_threshold: float = 0.0,
        usage_decay: float = 0.99,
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

        self.n_stages = n_stages
        self.quantizers = nn.ModuleList(
            VectorQuantizer(
                codebook_size,
                latent_dim,
                beta=beta,
                restart_threshold=restart_threshold,
                usage_decay=usage_decay,
            )
            for _ in range(n_stages)
        )

    def quantize(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """逐级量化残差，返回直通累加后的潜图与各级码。

        第 i 级量化上一级剩余的残差，残差按查表得到的码字推进，逐级都能看到真实的
        剩余误差。解码用的潜图取各级码字之和，梯度经直通路径回到编码器，码本由各级
        的码本损失更新。
        """
        dtype = z.dtype
        # 编码器输出先投到单位球面，各级都在这个尺度上工作。幅值恒定的好处是自洽：
        # 第一级就是单级量化的行为，各级残差的范数天然小于 1，解码潜图的尺度由级数
        # 决定而不随编码器输出漂移。
        values = F.normalize(z.float(), dim=1)
        accumulated = torch.zeros_like(values)
        residual = values
        codes: list[torch.Tensor] = []
        perplexities: list[torch.Tensor] = []
        total_loss = values.new_zeros(())
        for quantizer in self.quantizers:
            stage_q, index, loss, perplexity = quantizer(residual)
            codes.append(index)
            perplexities.append(perplexity)
            total_loss = total_loss + loss
            accumulated = accumulated + stage_q
            residual = residual - stage_q.detach()
        z_q = (values + (accumulated - values).detach()).to(dtype)
        return z_q, torch.stack(codes), total_loss, torch.stack(perplexities)

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.quantize(self.encoder(images))

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z_q))

    def lookup_stages(self, codes: torch.Tensor) -> torch.Tensor:
        """各级码字的嵌入之和，codes 形状 (级数, 批, 高, 宽)。"""
        total: torch.Tensor | None = None
        for quantizer, index in zip(self.quantizers, codes):
            value = quantizer.lookup(index)
            total = value if total is None else total + value
        return total

    def decode_from_codes(self, codes: torch.Tensor, grid: tuple[int, int] | None = None) -> torch.Tensor:
        if codes.dim() == 2:
            if grid is None:
                side = int(math.isqrt(codes.shape[1]))
                grid = (side, side)
            codes = codes.view(1, codes.shape[0], grid[0], grid[1])
        elif codes.dim() == 3:
            codes = codes.unsqueeze(0)
        if codes.dim() != 4:
            raise ValueError(f"码张量维度应为 2 到 4，实际 {codes.dim()}")
        return self.decode(self.lookup_stages(codes))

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


def load_weights(model: RVQVAE, state: dict[str, torch.Tensor]) -> None:
    """载入权重，键不匹配时报错。"""
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"量化器权重不匹配：缺少 {result.missing_keys}，多余 {result.unexpected_keys}")
