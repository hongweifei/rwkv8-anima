"""增量推理与整段前向的数值一致性。"""

from __future__ import annotations

import torch

from anima.rwkv8 import AnimaConfig, AnimaLM
from anima.rwkv8.rosa import ROSAState, rosa_sequence
from anima.tokens import TokenLayout


def _model() -> AnimaLM:
    layout = TokenLayout(n_image=64, n_tag=32)
    config = AnimaConfig(
        layout=layout,
        d_model=64,
        n_layer=2,
        n_head=4,
        ffn_ratio=2.0,
        deepembed=True,
        rosa=True,
        embed_attn_layers=(0, 1),
        chunk=8,
        grad_checkpoint=False,
    )
    torch.manual_seed(0)
    return AnimaLM(config).eval()


def test_step_matches_full_forward() -> None:
    model = _model()
    layout = model.cfg.layout
    torch.manual_seed(1)
    idx = torch.randint(0, layout.vocab_size, (2, 24))

    with torch.no_grad():
        expected = model(idx)[:, -1]

        states = model.init_state(2, 24, idx.device, model.head.weight.dtype)
        rosa = ROSAState()
        logits = None
        for position in range(idx.shape[1]):
            column = idx[:, position : position + 1]
            values = [rosa.push(int(token)) for token in column[:, 0].tolist()]
            hint = torch.tensor(values, dtype=torch.long).unsqueeze(1)
            logits = model.step(column, states, hint)

    assert torch.allclose(logits[:, -1], expected, atol=1e-4)


def test_generate_batch_shapes() -> None:
    model = _model()
    layout = model.cfg.layout
    prefix = torch.zeros(3, 5, dtype=torch.long)
    prefix[:, 0] = layout.bos
    prefix[:, -3] = layout.sep
    prefix[:, -2] = layout.img_start
    prefix[:, -1] = layout.grid_id(0)

    rows = model.generate_batch(
        prefix,
        12,
        temperature=1.0,
        top_k=8,
        stop_tokens={layout.img_end, layout.eos},
        allowed_tokens=set(range(layout.n_image)),
    )
    assert len(rows) == 3
    assert all(len(row) <= 12 for row in rows)
    assert all(layout.is_code(token) for row in rows for token in row)


def test_rosa_state_matches_sequence() -> None:
    tokens = [3, 1, 4, 1, 5, 3, 1, 4]
    state = ROSAState()
    assert [state.push(token) for token in tokens] == rosa_sequence(tokens)
