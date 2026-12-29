"""train-ledger / ledger/memory.py -- bytes of the four training states.

state_bytes(model, precision, optimizer) -> StateBytes    resident: params, grads, optim
activation_bytes_per_layer(model, micro_batch, flash)     transient: one layer, one micro-batch
No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

from ledger.model import ModelSpec

# bytes per parameter: compute-dtype params, grads, and the fp32 master copy
# (only when the compute dtype is not fp32).
PRECISION = {
    "fp32":          dict(param=4, grad=4, master=0),   # 16 B/param with Adam
    "bf16":          dict(param=2, grad=2, master=4),   # 16 B/param with Adam
    "bf16-fp32grad": dict(param=2, grad=4, master=4),   # Megatron default: 18 B/param
    "fp16":          dict(param=2, grad=2, master=4),   # 16 B + loss scale
}
OPTIMIZER = {"adam": 2, "adamw": 2, "sgd-momentum": 1, "sgd": 0}   # fp32 slots / param


@dataclass
class StateBytes:
    params_bytes: int
    grads_bytes: int
    optim_bytes: int     # fp32 master params + optimizer moments

    @property
    def total(self) -> int:
        return self.params_bytes + self.grads_bytes + self.optim_bytes


def bytes_per_param(precision: str, optimizer: str) -> tuple[int, int, int]:
    p = PRECISION[precision]
    return p["param"], p["grad"], p["master"] + 4 * OPTIMIZER[optimizer]


def state_bytes(model: ModelSpec, precision: str = "bf16", optimizer: str = "adam") -> StateBytes:
    n = model.params
    bp, bg, bo = bytes_per_param(precision, optimizer)
    return StateBytes(params_bytes=n * bp, grads_bytes=n * bg, optim_bytes=n * bo)


def activation_bytes_per_layer(model: ModelSpec, micro_batch: int = 1, flash: bool = True) -> float:
    """Korthikanti et al. 2022: s*b*h*(34 + 5*a*s/h) bytes per layer, bf16 activations.
    The 5*a*s/h term is the materialised score matrix (softmax out, dropout mask,
    dropout out); FlashAttention never stores it, so flash=True drops it."""
    s, b, h, a = model.seq_len, micro_batch, model.hidden, model.heads
    total = 34.0 * s * b * h
    if not flash:
        total += 5.0 * a * s * s * b
    return total


def llama_activation_bytes_per_layer(model: ModelSpec, micro_batch: int = 1) -> float:
    """One Llama block (RMSNorm, GQA, unfused SwiGLU, no dropout, FlashAttention), bf16.
    Per token: norm inputs 4h + QKV input 2h + Q 2h + K, V 4*kv_dim + output-projection
    input 2h + MLP input 2h + SwiGLU gate, silu(gate), up, product 8f."""
    h, f = model.hidden, model.ffn_hidden
    return model.seq_len * micro_batch * (12.0 * h + 4.0 * model.kv_dim + 8.0 * f)


def activation_bytes(model: ModelSpec, micro_batch: int = 1, flash: bool = True) -> float:
    """All layers, one micro-batch, no recompute, plus logits (bf16 + fp32 copy for the loss)."""
    logits = model.seq_len * micro_batch * model.vocab * (2 + 4)
    return model.layers * activation_bytes_per_layer(model, micro_batch, flash) + logits


def fmt(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(b) < 1000 or unit == "TB":
            return f"{b:7.2f} {unit}"
        b /= 1000
