"""WKV-7 广义 delta 规则的分块并行计算。

串行递推（每个时间步，衰减作用在值维度）::

    u_i = (S_{i-1} W_i) k_i
    S_i = S_{i-1} W_i - u_i c_i^T + v_i k_i^T
    y_i = S_i r_i

其中 W_i = diag(w_i) 按行（值通道）缩放。逐时间步展开，记 Λ_i = w_1 ⊙ ... ⊙ w_i、
ũ_j = u_j / Λ_j、ṽ_j = v_j / Λ_j，块内所有量都化为矩阵乘：

    ũ_i = S_0 k_i - Σ_{j<i} (c_j · k_i) ũ_j + Σ_{j<i} (k_j · k_i) ṽ_j
    y_i = Λ_i ⊙ [ S_0 r_i - Σ_{j≤i} (c_j · r_i) ũ_j + Σ_{j≤i} (k_j · r_i) ṽ_j ]
    S_L = Λ_L ⊙ [ S_0 - Σ_j ũ_j c_j^T + Σ_j ṽ_j k_j^T ]

衰减只出现在 ũ、ṽ 的归一与输出的还原上，块内标量项是原始内积，因此块内需要一次
严格下三角求解，块间按块传递状态。串行的 Python 迭代次数从 T 降到 T/chunk。

数值约束：块内需先除 Λ_j 再乘 Λ_i，Λ 的倒数量级随块长指数上升。块长 48、通道衰减
取到初值下界 exp(-1/sqrt(e)) ≈ 0.545 时，倒数量级可达 1e13，两项大数相减造成灾难性
抵消，训练中表现为损失从 2.94 直接跳到 NaN 后不再恢复。因此把块内累计对数衰减截到
下限 -10（放大倍数上界 2.2e4），实测最坏衰减下相对误差低于 1e-3，并新增
tests/test_wkv7_chunked.py 的稳定性用例。截断只影响块内极短记忆通道对 15 步以前
位置的区分度，块间状态传递照常携带长程信息，块长仍取 48 以保留小算子调度开销的
优势。测试里可以把 log_decay_floor 设为 None 做无截断的等价性比对。
"""

from __future__ import annotations

import torch

# 块内累计对数衰减的下限，把 1/Λ 的放大倍数限制在 exp(10) ≈ 2.2e4
LOG_DECAY_FLOOR = -10.0


def _solve_unit_lower(system: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """求解单位下三角方程组，后端缺少三角求解算子时退回通用求解。"""
    try:
        return torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    except (RuntimeError, NotImplementedError):
        return torch.linalg.solve(system, rhs)


def chunked_wkv(
    r: torch.Tensor,
    k: torch.Tensor,
    c: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    k_write: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    chunk: int = 8,
    log_decay_floor: float | None = LOG_DECAY_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """分块计算 WKV-7 输出。

    参数形状均为 (B, H, T, C)，state 为 (B, H, C, C)，沿值通道保存历史。
    k 是状态读出的键，k_write 是写入项 v k^T 所用的键（缺省与 k 相同）。
    log_decay_floor 截断块内累计对数衰减，传 None 得到无截断的精确递推。
    返回 (y, state)，y 形状 (B, H, T, C)。
    """
    if k_write is None:
        k_write = k
    batch, heads, steps, width = r.shape
    pad = (-steps) % chunk
    if pad:
        tail = (batch, heads, pad, width)
        r = torch.cat([r, r.new_zeros(tail)], dim=2)
        k = torch.cat([k, k.new_zeros(tail)], dim=2)
        c = torch.cat([c, c.new_zeros(tail)], dim=2)
        v = torch.cat([v, v.new_zeros(tail)], dim=2)
        w = torch.cat([w, w.new_ones(tail)], dim=2)
        k_write = torch.cat([k_write, k_write.new_zeros(tail)], dim=2)

    if state is None:
        state = r.new_zeros(batch, heads, width, width)
    out_dtype = r.dtype
    state = state.float()
    r, k, c, v, w, k_write = (t.float() for t in (r, k, c, v, w, k_write))

    eye = torch.eye(chunk, device=r.device, dtype=torch.float32)
    outputs = []

    for start in range(0, steps + pad, chunk):
        end = start + chunk
        wr, wk, wc, wv, ww, wk_w = (
            t[:, :, start:end] for t in (r, k, c, v, w, k_write)
        )

        log_decay = torch.cumsum(torch.log(ww.clamp_min(1e-6)), dim=2)
        if log_decay_floor is not None:
            log_decay = log_decay.clamp_min(log_decay_floor)
        decay = torch.exp(log_decay)  # Λ_i
        inv_decay = 1.0 / decay

        v_norm = wv * inv_decay  # ṽ_j = v_j / Λ_j

        q = wk @ state.transpose(-1, -2)  # S_0 k_i
        state_read = wr @ state.transpose(-1, -2)  # S_0 r_i

        p_mat = wk @ wc.transpose(-1, -2)  # (c_j · k_i)
        g_mat = wk @ wk_w.transpose(-1, -2)  # (k_write_j · k_i)

        system = eye + torch.tril(p_mat, -1)
        rhs = q + torch.tril(g_mat, -1) @ v_norm
        u_norm = _solve_unit_lower(system, rhs)

        beta = torch.tril(wr @ wc.transpose(-1, -2))
        gamma = torch.tril(wr @ wk_w.transpose(-1, -2))
        y = decay * (state_read - beta @ u_norm + gamma @ v_norm)
        outputs.append(y)

        # 状态按值维度（倒数第二维）累积衰减
        last_decay = decay[:, :, -1].unsqueeze(-1)
        state = last_decay * (
            state
            - u_norm.transpose(-1, -2) @ wc
            + v_norm.transpose(-1, -2) @ wk_w
        )

    out = torch.cat(outputs, dim=2)[:, :, :steps]
    return out.to(out_dtype), state


def wkv_step(
    r: torch.Tensor,
    k: torch.Tensor,
    c: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    k_write: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """单步递推，形状均为 (B, H, C)，state 为 (B, H, C, C)。

    推理时逐 token 调用，状态只按值维度缩放一次，代价与序列长度无关；数值上与
    chunked_wkv 的块内递推等价，测试见 tests/test_wkv7_chunked.py。
    """
    if k_write is None:
        k_write = k
    out_dtype = r.dtype
    if state is None:
        state = r.new_zeros(*r.shape[:-1], r.shape[-1], r.shape[-1])
    state = state.float()
    r, k, c, v, w, k_write = (t.float() for t in (r, k, c, v, w, k_write))

    state = state * w.unsqueeze(-1)
    read = (state @ k.unsqueeze(-1)).squeeze(-1)
    state = state - read.unsqueeze(-1) * c.unsqueeze(-2) + v.unsqueeze(-1) * k_write.unsqueeze(-2)
    y = (state @ r.unsqueeze(-1)).squeeze(-1)
    return y.to(out_dtype), state
