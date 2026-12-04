"""感知损失的数值检查。"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from anima.vq import PerceptualLoss


@pytest.fixture(scope="module")
def criterion() -> PerceptualLoss:
    pytest.importorskip("torchvision")
    return PerceptualLoss()


def test_identity_has_zero_loss(criterion: PerceptualLoss) -> None:
    image = torch.rand(1, 3, 64, 64) * 2 - 1
    assert criterion(image, image).item() == pytest.approx(0.0, abs=1e-5)


def test_blur_costs_more_than_exact(criterion: PerceptualLoss) -> None:
    image = torch.rand(1, 3, 64, 64) * 2 - 1
    blurred = F.avg_pool2d(image, 3, 1, 1)
    assert criterion(blurred, image).item() > criterion(image, image).item()


def test_gradient_reaches_prediction(criterion: PerceptualLoss) -> None:
    target = torch.rand(1, 3, 64, 64) * 2 - 1
    prediction = (torch.rand(1, 3, 64, 64) * 2 - 1).requires_grad_(True)
    criterion(prediction, target).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert criterion.training is False
