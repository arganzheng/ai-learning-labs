"""train-ledger / ledger/model.py -- model specification and parameter count.

ModelSpec describes a dense decoder-only Transformer (Llama style: RMSNorm,
GQA, SwiGLU MLP, untied input/output embeddings). No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelSpec:
    name: str
    layers: int            # L
    hidden: int            # h
    heads: int             # a
    vocab: int             # V
    seq_len: int           # s (training sequence length)
    ffn_hidden: int        # f (SwiGLU: three h x f matrices)
    kv_heads: int | None = None     # GQA groups; None = MHA
    tie_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def kv_dim(self) -> int:
        return (self.kv_heads or self.heads) * self.head_dim

    @property
    def layer_params(self) -> int:
        h, f = self.hidden, self.ffn_hidden
        attn = h * h + 2 * h * self.kv_dim + h * h      # Wq, Wk, Wv, Wo
        mlp = 3 * h * f                                 # gate, up, down
        norms = 2 * h                                   # two RMSNorms
        return attn + mlp + norms

    @property
    def embedding_params(self) -> int:
        emb = self.vocab * self.hidden
        return emb if self.tie_embeddings else 2 * emb

    @property
    def params(self) -> int:
        """N: total trainable parameters."""
        return self.layers * self.layer_params + self.embedding_params + self.hidden

    @property
    def non_embedding_params(self) -> int:
        return self.params - self.embedding_params


def llama3_8b() -> ModelSpec:
    return ModelSpec("llama3-8b", layers=32, hidden=4096, heads=32, vocab=128256,
                     seq_len=8192, ffn_hidden=14336, kv_heads=8)


def llama3_70b() -> ModelSpec:
    return ModelSpec("llama3-70b", layers=80, hidden=8192, heads=64, vocab=128256,
                     seq_len=8192, ffn_hidden=28672, kv_heads=8)


def llama3_405b() -> ModelSpec:
    return ModelSpec("llama3-405b", layers=126, hidden=16384, heads=128, vocab=128256,
                     seq_len=8192, ffn_hidden=53248, kv_heads=8)
