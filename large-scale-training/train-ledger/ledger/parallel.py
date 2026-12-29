"""train-ledger / ledger/parallel.py -- parallelism as state placement.

Input : ModelSpec + StateBytes (from article 1) + ParallelConfig
Output: per-GPU state bytes and per-step communication bytes, broken down
        by parallel dimension and by collective type.

Interface relied upon from article 1 (kept minimal on purpose):
  ledger.model.ModelSpec   fields: layers, hidden, heads, vocab, seq_len,
                           ffn_hidden, params  (optional: kv_heads)
  ledger.memory.StateBytes fields: params_bytes, grads_bytes, optim_bytes
  ledger.memory.state_bytes(model, precision, optimizer) -> StateBytes
No torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ledger.model import ModelSpec
from ledger.memory import StateBytes, state_bytes

# --------------------------------------------------------------------------
# collectives: bytes each rank sends (== receives) for a payload of S bytes.
# S follows the usual convention: all_reduce -> per-rank buffer; all_gather /
# reduce_scatter / all_to_all -> total (concatenated) size; send_recv -> message.
# --------------------------------------------------------------------------
def coll_bytes(kind: str, n: int, S: float) -> float:
    if n <= 1 and kind != "send_recv":
        return 0.0
    if kind == "all_reduce":
        return 2 * (n - 1) / n * S
    if kind in ("all_gather", "reduce_scatter", "all_to_all"):
        return (n - 1) / n * S
    if kind == "send_recv":
        return S
    raise ValueError(kind)


@dataclass
class MoESpec:
    num_experts: int = 1
    topk: int = 1
    expert_fraction: float = 0.0     # share of params living in experts
    capacity_factor: float = 1.0     # >1 models padding / imbalance (rho)


@dataclass
class ParallelConfig:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    ep: int = 1
    zero_stage: int = 0              # 0 = DDP, 1/2/3 = ZeRO-1/2/3 (3 == FSDP)
    sequence_parallel: bool = True   # Megatron SP inside the TP group
    cp_kind: str = "ring"            # "ring" | "allgather" | "ulysses"
    reshard_after_forward: bool = True   # ZeRO-3 / FSDP2: free full params after forward
    defer_grad_reduction: bool = False   # ZeRO-3 / FSDP2: reduce-scatter only once per step
    hsdp_shard: int | None = None    # HSDP: shard group size (None = flat)
    micro_batch: int = 1
    num_microbatches: int = 1
    vp: int = 1                      # virtual stages per PP rank (interleaved 1F1B)
    act_bytes: int = 2               # bf16 activations
    moe: MoESpec = field(default_factory=MoESpec)

    @property
    def world(self) -> int:
        return self.tp * self.pp * self.dp * self.cp

    @property
    def grad_replicas(self) -> int:
        """ranks holding a replica of the same parameter shard: gradients are
        reduced over dp x cp (Megatron's dp-cp group)."""
        return self.dp * self.cp


@dataclass
class Comm:
    dim: str                         # "tp" | "cp" | "pp" | "dp" | "ep"
    kind: str                        # collective type
    link: str                        # "nvlink" | "ib"
    bytes: float                     # per GPU per step (sent)
    overlap: str                     # "yes" | "partial" | "no"


@dataclass
class Placement:
    per_gpu: StateBytes
    comms: list[Comm]
    bubble_fraction: float           # PP bubble as share of total step time
    tokens_per_gpu_per_mb: int

    def total_bytes(self, dim: str | None = None) -> float:
        return sum(c.bytes for c in self.comms if dim is None or c.dim == dim)

    def by_kind(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for c in self.comms:
            out[c.kind] = out.get(c.kind, 0.0) + c.bytes
        return out

def _shard_factors(cfg: ParallelConfig) -> tuple[float, float, float]:
    """(params, grads, optim) divisors from the ZeRO stage over the DP replicas."""
    n = cfg.grad_replicas if cfg.hsdp_shard is None else cfg.hsdp_shard
    p = n if cfg.zero_stage >= 3 else 1
    g = n if cfg.zero_stage >= 2 else 1
    o = n if cfg.zero_stage >= 1 else 1
    return p, g, o


def per_gpu_state(model: ModelSpec, st: StateBytes, cfg: ParallelConfig) -> StateBytes:
    """model-parallel (tp, pp, ep) divides every byte; ZeRO divides by stage."""
    fp, fg, fo = _shard_factors(cfg)
    mp = cfg.tp * cfg.pp
    dense, expert = 1.0 - cfg.moe.expert_fraction, cfg.moe.expert_fraction

    def split(total: float, zero_div: float) -> float:
        # expert params are additionally split by EP; their DP group is dp/ep
        d = total * dense / mp / zero_div
        e = total * expert / (mp * cfg.ep) / max(zero_div / cfg.ep, 1.0)
        return d + e

    return StateBytes(
        params_bytes=int(split(st.params_bytes, fp)),
        grads_bytes=int(split(st.grads_bytes, fg)),
        optim_bytes=int(split(st.optim_bytes, fo)),
    )


def activation_bytes_per_layer(model: ModelSpec, cfg: ParallelConfig, flash: bool = True) -> float:
    """Korthikanti et al. 2022: s*b*h*(34 + 5*a*s/h) bytes per layer, divided by
    TP (with SP the whole term) and by CP; FlashAttention drops the 5*a*s/h term."""
    s, b, h, a = model.seq_len, cfg.micro_batch, model.hidden, model.heads
    per = s * b * h * 34.0
    if not flash:
        per += 5.0 * a * s * s * b
    return per / (cfg.tp * cfg.cp)


def pp_bubble_fraction(p: int, m: int, vp: int = 1) -> float:
    """1F1B / GPipe: (p-1) idle slots against m useful ones per stage.
    Interleaved 1F1B with vp chunks shrinks each slot by 1/vp."""
    if p <= 1:
        return 0.0
    bubble = (p - 1) / vp
    return bubble / (m + bubble)

def place(model: ModelSpec, st: StateBytes, cfg: ParallelConfig) -> Placement:
    L_stage = model.layers / cfg.pp
    m = cfg.num_microbatches
    tok = model.seq_len * cfg.micro_batch // cfg.cp            # tokens per GPU per micro-batch
    S_act = tok * model.hidden * cfg.act_bytes                 # one activation tensor
    comms: list[Comm] = []

    # ---- TP: 2 collectives fwd + 2 bwd per layer on an activation-sized tensor
    if cfg.tp > 1:
        per_call = coll_bytes("all_reduce", cfg.tp, S_act)     # AG + RS pair costs the same
        total = 4 * per_call * L_stage * m
        if cfg.sequence_parallel:
            comms.append(Comm("tp", "all_gather", "nvlink", total / 2, "partial"))
            comms.append(Comm("tp", "reduce_scatter", "nvlink", total / 2, "partial"))
        else:
            comms.append(Comm("tp", "all_reduce", "nvlink", total, "no"))

    # ---- CP: ring passes K,V blocks (and dK,dV in bwd); "allgather" gathers K,V once and
    #      reduce-scatters dK,dV; Ulysses all-to-alls Q,O (width h) and K,V (width kv_dim)
    if cfg.cp > 1:
        kv_heads = getattr(model, "kv_heads", None) or model.heads
        head_dim = model.hidden // model.heads
        kv_block = tok * 2 * (kv_heads * head_dim / cfg.tp) * cfg.act_bytes       # K and V, this rank's heads
        if cfg.cp_kind == "ring":
            per_layer = 3 * (cfg.cp - 1) * kv_block            # fwd: K,V ; bwd: K,V + dK,dV
            comms.append(Comm("cp", "send_recv", "ib", per_layer * L_stage * m, "yes"))
        elif cfg.cp_kind == "allgather":
            total = (cfg.cp - 1) * kv_block * L_stage * m      # fwd: K,V ; bwd: dK,dV, same size
            comms.append(Comm("cp", "all_gather", "ib", total, "no"))
            comms.append(Comm("cp", "reduce_scatter", "ib", total, "no"))
        else:
            per_layer = 4 * coll_bytes("all_to_all", cfg.cp, S_act / cfg.tp + kv_block / 2)
            comms.append(Comm("cp", "all_to_all", "ib", per_layer * L_stage * m, "no"))

    # ---- PP: activations cross stage boundaries; with SP the tensor is 1/tp of S_act
    if cfg.pp > 1:
        S_pp = S_act / (cfg.tp if cfg.sequence_parallel else 1)
        comms.append(Comm("pp", "send_recv", "ib", 2 * S_pp * m * cfg.vp, "yes"))

    # ---- DP / ZeRO / FSDP / HSDP on this GPU's own (tp, pp) shard of the model
    n = cfg.grad_replicas
    local_params = st.params_bytes / (cfg.tp * cfg.pp)         # bf16 params on this rank
    local_grads = st.grads_bytes / (cfg.tp * cfg.pp)
    if n > 1:
        shard_n = cfg.hsdp_shard or n
        repl_n = n // shard_n
        if cfg.zero_stage == 0:
            comms.append(Comm("dp", "all_reduce", "ib", coll_bytes("all_reduce", n, local_grads), "yes"))
        else:
            # passes per step. ZeRO-1 reduces once, after the last micro-batch; ZeRO-2/3 reduce
            # after every backward. ZeRO-1/2 gather updated params once; ZeRO-3 gathers before
            # each forward and backward unless the full params are kept.
            rs = 1 if cfg.zero_stage == 1 or cfg.defer_grad_reduction else m
            if cfg.zero_stage < 3:
                ag = 1
            elif cfg.defer_grad_reduction:                     # params kept between a backward and the next forward
                ag = m + 1 if cfg.reshard_after_forward else 1
            else:
                ag = 2 * m if cfg.reshard_after_forward else m
            comms.append(Comm("dp", "reduce_scatter", "ib", rs * coll_bytes("reduce_scatter", shard_n, local_grads), "yes"))
            comms.append(Comm("dp", "all_gather", "ib", ag * coll_bytes("all_gather", shard_n, local_params), "yes"))
            if repl_n > 1:                                     # HSDP: reduce across replica groups
                comms.append(Comm("dp", "all_reduce", "ib",
                                  coll_bytes("all_reduce", repl_n, local_grads / shard_n), "yes"))

    # ---- EP: dispatch + combine all-to-all, fwd and bwd, on routed tokens
    if cfg.ep > 1 and cfg.moe.num_experts > 1:
        routed = tok * model.hidden * cfg.act_bytes * cfg.moe.topk * cfg.moe.capacity_factor
        per_layer = 4 * coll_bytes("all_to_all", cfg.ep, routed)
        comms.append(Comm("ep", "all_to_all", "ib", per_layer * L_stage * m, "partial"))

    return Placement(per_gpu_state(model, st, cfg), comms,
                     pp_bubble_fraction(cfg.pp, m, cfg.vp), tok)

from ledger.memory import fmt


def report(model, cfg):
    p = place(model, state_bytes(model, "bf16", "adam"), cfg)
    g = p.per_gpu
    z = ""
    if cfg.zero_stage >= 3:
        z = f" defer={cfg.defer_grad_reduction} reshard={cfg.reshard_after_forward}"
    print(f"{model.name}: s={model.seq_len} tp={cfg.tp} cp={cfg.cp} pp={cfg.pp} dp={cfg.dp} "
          f"zero={cfg.zero_stage}{z} mb={cfg.micro_batch} m={cfg.num_microbatches} v={cfg.vp} -> {cfg.world} GPUs")
    print(f"  per-GPU state : params {fmt(g.params_bytes)}  grads {fmt(g.grads_bytes)}  "
          f"optim {fmt(g.optim_bytes)}  total {fmt(g.total)}")
    print(f"  activation/layer/GPU (34sbh, 1 mb): {fmt(activation_bytes_per_layer(model, cfg))}   "
          f"layers/stage {model.layers / cfg.pp:.1f}   tokens/GPU/mb {p.tokens_per_gpu_per_mb}")
    print(f"  PP bubble fraction: {p.bubble_fraction:.3f}")
    for c in p.comms:
        print(f"  {c.dim:<3} {c.kind:<15} {c.link:<7} {fmt(c.bytes)}  overlap={c.overlap}")
    nv = sum(c.bytes for c in p.comms if c.link == "nvlink"); ib = sum(c.bytes for c in p.comms if c.link == "ib")
    print(f"  total per GPU per step: {fmt(nv + ib)}  (nvlink {fmt(nv)}, ib {fmt(ib)})")


if __name__ == "__main__":
    from ledger.model import llama3_405b, llama3_70b

    # Llama 3 405B, 16384 GPUs (Table 4 of the Llama 3 paper), global batch 16M tokens
    # s = 8192: TP=8 CP=1 PP=16 DP=128, 16 sequences per DP group
    m405 = llama3_405b()
    report(m405, ParallelConfig(tp=8, cp=1, pp=16, dp=128, zero_stage=1,
                                micro_batch=1, num_microbatches=16))
    # s = 131072: TP=8 CP=16 PP=16 DP=8, 16 sequences per DP group
    m405_long = llama3_405b(); m405_long.seq_len = 131072
    report(m405_long, ParallelConfig(tp=8, cp=16, pp=16, dp=8, zero_stage=1,
                                     micro_batch=1, num_microbatches=16))
    # same model, ZeRO-3 / FSDP only over 16384 GPUs; one sequence per GPU
    report(m405, ParallelConfig(dp=16384, zero_stage=3, micro_batch=1, num_microbatches=1))
    # 70B on 1024 GPUs, 512 sequences per step: two PP placements ...
    m70 = llama3_70b()
    report(m70, ParallelConfig(tp=8, pp=8, dp=16, zero_stage=1, num_microbatches=32))
    report(m70, ParallelConfig(tp=8, pp=4, dp=32, zero_stage=1, num_microbatches=16, vp=2))
    # ... and TP + FSDP without PP: default, deferred reduction, and no reshard after forward
    for defer, reshard in ((False, True), (True, True), (True, False)):
        report(m70, ParallelConfig(tp=8, dp=128, zero_stage=3, num_microbatches=4,
                                   defer_grad_reduction=defer, reshard_after_forward=reshard))
