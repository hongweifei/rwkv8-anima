"""计算设备选择。"""

from __future__ import annotations

import torch


def resolve_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        return f"{properties.name}（{properties.total_memory / 1e9:.1f} GB，bf16={torch.cuda.is_bf16_supported()}）"
    return "CPU"
