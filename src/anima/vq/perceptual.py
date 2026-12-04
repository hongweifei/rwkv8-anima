"""感知损失：取预训练 VGG16 的多尺度特征距离，补足逐像素 L1 抹掉的高频细节。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# 取 relu1_2、relu2_2、relu3_3、relu4_3 四处特征，深层权重更大，
# 使损失偏向结构与纹理而非像素级的颜色接近
_LAYER_INDICES = (3, 8, 15, 22)
_LAYER_WEIGHTS = (0.03125, 0.0625, 0.125, 0.25)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class PerceptualLoss(nn.Module):
    """VGG16 特征空间的 L1 距离，输入取 [-1, 1] 区间的图像。

    特征网络的参数冻结，且始终处于推理模式：批归一化使用预训练统计量，
    否则重建质量会反过来改变归一化的基准。
    """

    def __init__(self) -> None:
        super().__init__()
        # 特征网络体积较大，且只有启用感知损失时才需要，放在构造点导入
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        slices: list[nn.Module] = []
        previous = 0
        for index in _LAYER_INDICES:
            slices.append(features[previous : index + 1])
            previous = index + 1
        self.slices = nn.ModuleList(slices)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True) -> PerceptualLoss:
        super().train(False)
        return self

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = (prediction.float() - self.mean) / self.std
        target = (target.float() - self.mean) / self.std
        loss = prediction.new_zeros(())
        for weight, layer in zip(_LAYER_WEIGHTS, self.slices, strict=True):
            prediction = layer(prediction)
            with torch.no_grad():
                target = layer(target)
            loss = loss + weight * F.l1_loss(prediction, target)
        return loss
