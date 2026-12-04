"""设备选择与精度控制：CPU 路径必须可训练、可推理。"""

from __future__ import annotations

import torch

from anima.device import (
    autocast_dtype,
    backend_name,
    describe_device,
    maybe_autocast,
    peak_memory,
    resolve_device,
    synchronize,
)
from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.tokens import TokenLayout
from anima.vq import VQVAE


def test_cpu_device_reports_and_synchronizes() -> None:
    device = resolve_device("cpu")
    assert device.type == "cpu"
    assert backend_name(device) == "CPU"
    assert describe_device(device) == "CPU"
    assert autocast_dtype(device) is None
    # 无设备可等待，调用应为空操作
    synchronize(device)
    assert peak_memory(device) == 0.0


def test_accelerator_backend_is_named_explicitly() -> None:
    device = resolve_device()
    if device.type == "cuda":
        assert backend_name(device) == ("ROCm" if torch.version.hip else "CUDA")
        assert backend_name(device) in describe_device(device)


def test_autocast_disabled_on_cpu() -> None:
    with maybe_autocast(torch.device("cpu"), True):
        value = torch.ones(2)
    assert value.dtype is torch.float32


def test_scaler_disabled_on_cpu() -> None:
    device = torch.device("cpu")
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_dtype(device) == torch.float16)
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    loss = parameter.sum()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    assert parameter.item() < 1.0


def test_vq_trains_on_cpu() -> None:
    device = torch.device("cpu")
    model = VQVAE(downsample=8, base_channels=8, latent_dim=16, codebook_size=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.randn(2, 3, 32, 40)
    with maybe_autocast(device, True):
        output = model(images)
    output["loss"].backward()
    optimizer.step()
    assert output["codes"].shape == (2, 4, 5)


def test_language_model_trains_and_generates_on_cpu() -> None:
    device = torch.device("cpu")
    layout = TokenLayout(n_image=16, n_tag=8)
    config = AnimaConfig(
        layout=layout,
        d_model=32,
        n_layer=1,
        n_head=2,
        ffn_ratio=2.0,
        deepembed=True,
        rosa=True,
        dea_layers=(0,),
        chunk=4,
        grad_checkpoint=False,
    )
    model = AnimaLM(config)
    inputs = torch.randint(0, layout.vocab_size, (2, 12))
    targets = torch.randint(0, layout.vocab_size, (2, 12))
    _, loss = model(inputs, targets)
    loss.backward()

    prefix = torch.zeros(1, 4, dtype=torch.long)
    prefix[:, 0] = layout.bos
    prefix[:, -2] = layout.sep
    prefix[:, -1] = layout.img_start
    codes = model.generate_batch(
        prefix, 6, top_k=4, allowed_tokens=set(range(layout.n_image))
    )
    assert all(code < layout.n_image for code in codes[0])
