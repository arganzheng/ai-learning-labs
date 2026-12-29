"""train-ledger / ledger/flops.py -- FLOPs per token, MFU / HFU, step-time bound.
No torch dependency.
"""
from __future__ import annotations

from ledger.model import ModelSpec

H100_SXM_BF16_DENSE = 989e12        # nominal, no sparsity
A100_SXM_BF16_DENSE = 312e12


def flops_per_token(model: ModelSpec, causal: bool = True) -> float:
    """Forward + backward FLOPs per token.
    6 x (every parameter that sits in a GEMM: non-embedding params + output head h*V):
      forward 2 FLOP/param, backward 4 (dgrad + wgrad).
    + attention scores: QK^T and PV are 2*s*h each per token forward, x3 with backward
      = 12*s*h per layer; a causal mask halves the useful work (Megatron counts it so)."""
    gemm_params = model.non_embedding_params + model.hidden * model.vocab
    attn = 12.0 * model.layers * model.seq_len * model.hidden
    return 6.0 * gemm_params + (attn / 2 if causal else attn)


def flops_per_token_6n(model: ModelSpec) -> float:
    """The textbook 6N, N = all parameters."""
    return 6.0 * model.params


def recompute_factor(model: ModelSpec, policy: str) -> float:
    """hardware FLOPs / model FLOPs under an activation-recompute policy."""
    if policy == "none":
        return 1.0
    if policy == "full":                 # one extra forward: (2 + 4 + 2) / 6
        return 4.0 / 3.0
    if policy == "selective":            # only the two score matmuls are recomputed
        return 1.0 + 2.0 * model.layers * model.seq_len * model.hidden / flops_per_token(model)
    raise ValueError(policy)


def mfu(model: ModelSpec, tokens_per_sec: float, n_gpus: int, peak_flops: float) -> float:
    """PaLM: observed tokens/s over the tokens/s a system at peak FLOPS would reach,
    counting only the FLOPs the model needs (recompute excluded)."""
    return tokens_per_sec * flops_per_token(model) / (n_gpus * peak_flops)


def hfu(model: ModelSpec, tokens_per_sec: float, n_gpus: int, peak_flops: float,
        recompute: str = "none") -> float:
    """Hardware FLOPs utilisation: mfu() with the recomputed FLOPs counted as useful."""
    return mfu(model, tokens_per_sec, n_gpus, peak_flops) * recompute_factor(model, recompute)


def step_time_lower_bound(model: ModelSpec, tokens_per_step: int, n_gpus: int,
                          peak_flops: float = H100_SXM_BF16_DENSE, mfu_target: float = 1.0) -> float:
    """seconds/step if every GPU sustained mfu_target x peak on the model's own FLOPs."""
    return tokens_per_step * flops_per_token(model) / (n_gpus * peak_flops * mfu_target)
