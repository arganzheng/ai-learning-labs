"""大规模训练工程（04、06）— 不用 GPU，实测 DeepSpeed Stage 3 与 FSDP2 同时活着多少完整参数、发多少通信。

    python 04_06_live_params.py                    # 全部，约几分钟
    python 04_06_live_params.py ds-default         # DeepSpeed 默认阈值
    python 04_06_live_params.py ds-near            # 只预取一层左右
    python 04_06_live_params.py fsdp               # FSDP2，与 torchtitan 相同的分组方式，默认设置
    python 04_06_live_params.py fsdp-defer         # 归约推迟到最后一个 micro-batch（fsdp_defer_gradient_reduction）
    python 04_06_live_params.py fsdp-keep          # 再加上前向之后不释放参数（fsdp_reshard_after_forward="never"）

为什么 CPU 能测：取回、预取、释放的判断只数参数元素个数，通信字节只看张量大小，都与硬件无关。
8 个 CPU 进程用 gloo 通信，跑的是真的 DeepSpeed 和 PyTorch 代码。

模型是文章里的 1.5B Llama 每个维度缩到 1/8（矩阵的元素数正好是 1/64），DeepSpeed 的阈值也缩到 1/64，
module 的个数和顺序不变。所以「占 N 的几分之几」与原尺寸相同；打印时乘 64 换回原尺寸。
序列只有 16 个 token：参数的取回和归约与序列长度无关。

不能测的：激活、分配器碎片、耗时、GPU 上的峰值显存。
需要 deepspeed==0.20.4 与较新的 PyTorch（fsdp 用到 torch.distributed.fsdp.fully_shard）。
"""
import argparse
import json
import os
import socket
from collections import defaultdict

os.environ.setdefault("DS_ACCELERATOR", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

WORLD, SCALE = 8, 64
H, HEADS, KV, FFN, VOCAB, LAYERS, SEQ = 256, 32, 8, 1024, 16032, 16, 16   # 原尺寸 2048 / 32 / 8 / 8192 / 128256 / 16 / 8192
GB = 1e9


# ---------------------------------------------------------------- 模型：每个权重是一个 nn.Linear

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * self.weight


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        hd = H // HEADS
        self.attn_norm = RMSNorm(H)
        self.wq, self.wk = nn.Linear(H, H, bias=False), nn.Linear(H, KV * hd, bias=False)
        self.wv, self.wo = nn.Linear(H, KV * hd, bias=False), nn.Linear(H, H, bias=False)
        self.ffn_norm = RMSNorm(H)
        self.w1, self.w3 = nn.Linear(H, FFN, bias=False), nn.Linear(H, FFN, bias=False)
        self.w2 = nn.Linear(FFN, H, bias=False)

    def forward(self, x):
        b, s, _ = x.shape
        y = self.attn_norm(x)
        q = self.wq(y).view(b, s, HEADS, -1).transpose(1, 2)
        k, v = (w(y).view(b, s, KV, -1).transpose(1, 2).repeat_interleave(HEADS // KV, 1) for w in (self.wk, self.wv))
        x = x + self.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, H))
        y = self.ffn_norm(x)
        return x + self.w2(F.silu(self.w1(y)) * self.w3(y))


class Llama(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(VOCAB, H)
        self.layers = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = RMSNorm(H)
        self.lm_head = nn.Linear(H, VOCAB, bias=False)

    def forward(self, ids):
        x = self.tok_embeddings(ids)
        for block in self.layers:
            x = block(x)
        logits = self.lm_head(self.norm(x))
        return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten())


N = 2 * VOCAB * H + LAYERS * (2 * H * H + 2 * H * (H // HEADS) * KV + 3 * H * FFN + 2 * H) + H


# ---------------------------------------------------------------- 数集合通信：包住 torch.distributed 的调用

class CommLog:
    """记下每次 all-gather 的输出、reduce-scatter 的输入有多大（元素数、字节）。"""
    AG = ("all_gather_single", "all_gather_into_tensor", "all_gather")
    RS = ("reduce_scatter_single", "reduce_scatter_tensor", "reduce_scatter")

    def __init__(self):
        self.calls, self._inside = [], False
        for kind, names in (("AG", self.AG), ("RS", self.RS)):
            for name in names:
                if hasattr(dist, name):
                    setattr(dist, name, self._wrap(getattr(dist, name), kind))

    def _wrap(self, fn, kind):
        def inner(*args, **kw):
            if self._inside:                       # 一个接口内部又调了另一个，只记最外层
                return fn(*args, **kw)
            big = _first(args, kw, 0 if kind == "AG" else 1)
            tensors = big if isinstance(big, (list, tuple)) else [big]
            self.calls.append((kind, sum(t.numel() for t in tensors), sum(t.numel() * t.element_size() for t in tensors)))
            self._inside = True
            try:
                return fn(*args, **kw)
            finally:
                self._inside = False
        return inner

    def take(self):
        out, self.calls = self.calls, []
        return out


def _first(args, kw, pos):
    names = (("output_tensor", "tensor_list"), ("input_tensor", "input", "tensor", "input_list"))[pos]
    return args[pos] if len(args) > pos else next(kw[n] for n in names if n in kw)


def _sum(calls, kind):
    picked = [c for c in calls if c[0] == kind]
    return len(picked), sum(c[1] for c in picked), sum(c[2] for c in picked)


# ---------------------------------------------------------------- DeepSpeed Stage 3

def _ds_config(near):
    z = {"stage": 3, "overlap_comm": True, "contiguous_gradients": True, "reduce_bucket_size": 5e7,
         "stage3_prefetch_bucket_size": 5e7, "stage3_param_persistence_threshold": 1e5,
         "stage3_max_live_parameters": 6e7 if near else 1e9, "stage3_max_reuse_distance": 0 if near else 1e9,
         "sub_group_size": 1e9}
    for key, value in z.items():
        if not isinstance(value, bool) and key != "stage":
            z[key] = int(value / SCALE)
    return {"train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": 2, "gradient_clipping": 1.0,
            "steps_per_print": 10 ** 9, "bf16": {"enabled": True}, "zero_optimization": z,
            "optimizer": {"type": "AdamW", "params": {"lr": 3e-4, "torch_adam": True}}}


def run_ds(rank, near, log):
    import deepspeed
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus as S
    from deepspeed.runtime.zero.partitioned_param_coordinator import PartitionedParameterCoordinator as Coord

    deepspeed.init_distributed(dist_backend="gloo", verbose=False)
    cfg = _ds_config(near)
    torch.manual_seed(0)
    with deepspeed.zero.Init(config_dict_or_path=cfg, dtype=torch.bfloat16):
        model = Llama()
    engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=cfg)
    params = [p for p in model.parameters() if not p.ds_persist]
    names = {m.ds_id: n for n, m in model.named_modules() if hasattr(m, "ds_id")}
    assert sum(p.ds_numel for p in model.parameters()) == N
    trace = []

    def record(event, module, forward):
        # INFLIGHT：all-gather 已发出，完整大小的显存已经分配，要算进去
        live = sum(p.ds_numel for p in params if p.ds_status in (S.AVAILABLE, S.INFLIGHT))
        trace.append((event, names.get(module.ds_id, "?"), "fwd" if forward else "bwd", live))

    fetch, release = Coord.fetch_sub_module, Coord.release_sub_module

    def fetch_(self, module, forward):
        fetch(self, module, forward)
        record("fetch", module, forward)

    def release_(self, module, forward=False):
        release(self, module, forward)
        record("release", module, forward)

    Coord.fetch_sub_module, Coord.release_sub_module = fetch_, release_
    persist = sum(p.ds_numel for p in model.parameters()) - sum(p.ds_numel for p in params)
    return _train(rank, log, trace, lambda ids: engine(ids), engine.backward, lambda last: engine.step(), m=2,
                  extra={"persistent_numel": persist})


# ---------------------------------------------------------------- FSDP2，按 torchtitan 0.5.0 apply_fsdp_to_decoder 的分组

def run_fsdp(rank, name, log):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    dist.init_process_group("gloo")
    torch.manual_seed(0)
    model = Llama()                                                    # 主参数 fp32
    kw = dict(mesh=init_device_mesh("cpu", (WORLD,)),
              mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    kw["reshard_after_forward"] = name != "fsdp-keep"
    fully_shard(model.tok_embeddings, **kw)
    model.tok_embeddings.set_unshard_in_backward(False)                # embedding 的反向不读权重
    fully_shard([model.norm, model.lm_head], **{**kw, "reshard_after_forward": False})
    for block in model.layers:
        fully_shard(block, **kw)
    fully_shard(model, **kw)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    groups = {}
    for path, module in model.named_modules():
        state = getattr(module, "_get_fsdp_state", None)
        for g in (state()._fsdp_param_groups if state else []):
            groups.setdefault(id(g), (g, path))
    trace = []

    def live():
        total = 0
        for g, _ in groups.values():
            full = [getattr(p, "_unsharded_param", None) for p in g.fsdp_params]
            held = [t.numel() for t in full if t is not None and t.untyped_storage().size() > 0]
            # all-gather 已发出、还没拆回各个参数：缓冲区已经是完整大小
            total += sum(held) if held else (sum(p._orig_size.numel() for p in g.fsdp_params) if g._all_gather_result is not None else 0)
        return total

    def watch(method, event):
        fn = getattr(FSDPParamGroup, method)

        def inner(self, *a, **k):
            out = fn(self, *a, **k)
            trace.append((event, groups[id(self)][1] if id(self) in groups else "?", self._training_state.name, live()))
            return out
        setattr(FSDPParamGroup, method, inner)

    watch("unshard", "fetch")
    watch("wait_for_unshard", "fetch")
    watch("reshard", "release")

    def step(last):
        if last:
            opt.step()
            opt.zero_grad()

    def before(last):                                                  # 与 torchtitan training_engine.py 的三行相同
        if name != "fsdp":
            model.set_is_last_backward(last)
            model.set_reshard_after_backward(last)
            model.set_requires_gradient_sync(last)
    return _train(rank, log, trace, lambda ids: model(ids), lambda loss: loss.backward(), step, m=4, extra={}, before=before)


# ---------------------------------------------------------------- 共用的训练循环与汇报

def _train(rank, log, trace, forward, backward, step, m, extra, before=lambda last: None):
    log.take()
    micro, gen = [], torch.Generator().manual_seed(rank)
    for i in range(4 * m):                                             # 4 个 step
        before((i + 1) % m == 0)
        ids = torch.randint(0, VOCAB, (1, SEQ), generator=gen)
        loss = forward(ids)
        backward(loss)
        calls = log.take()                                             # 只要前向和反向，不含裁剪与更新
        step((i + 1) % m == 0)
        log.take()
        micro.append({"loss": loss.item(), "trace": list(trace), "calls": calls})
        trace.clear()
    return {"micro": micro, "m": m, **extra}


def _report(name, res):
    print(f"\n== {name}：N = {N:,}（原尺寸约 {N * SCALE / 1e9:.2f}B），{WORLD} 进程，累积 {res['m']} 个 micro-batch，4 个 step")
    print("micro  活着的峰值      换回原尺寸   出现在                     all-gather            reduce-scatter       发出（原尺寸）")
    for i, mb in enumerate(res["micro"]):
        event, where, phase, peak = max(mb["trace"], key=lambda t: t[3])
        nag, eag, bag = _sum(mb["calls"], "AG")
        nrs, ers, brs = _sum(mb["calls"], "RS")
        sent = (bag + brs) * (WORLD - 1) / WORLD * SCALE / GB
        print(f"{i + 1:4d}   {peak / N:5.3f} N       {peak * SCALE * 2 / GB:5.2f} GB   {phase + ' ' + where:26s} "
              f"{nag:3d} 次 {eag / N:5.3f} N   {nrs:3d} 次 {ers / N:5.3f} N   {sent:6.2f} GB")
    m = res["m"]
    step = [c for mb in res["micro"][-m:] for c in mb["calls"]]
    (nag, eag, bag), (nrs, ers, brs) = _sum(step, "AG"), _sum(step, "RS")
    print(f"最后一个 step 合计：all-gather {nag} 次 {eag / N:.3f} N，reduce-scatter {nrs} 次 {ers / N:.3f} N；"
          f"{(bag + brs) / N:.2f} 字节 / 参数，每卡发出 {(bag + brs) * (WORLD - 1) / WORLD * SCALE / GB:.2f} GB（原尺寸）")
    last = res["micro"][-1]["trace"]
    mids = [t[3] for t in last if t[0] == "fetch" and t[1].startswith("layers.7")]
    print(f"最后一个 micro-batch 走到第 8 层时活着：{', '.join(f'{v * SCALE * 2 / GB:.2f}' for v in sorted(set(mids)))} GB（原尺寸）")
    if "persistent_numel" in res:
        print(f"低于阈值、一直不切开的小参数：{res['persistent_numel']:,} 个元素，不计入上表")


def _worker(rank, port, name, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(WORLD), LOCAL_SIZE=str(WORLD))
    torch.set_num_threads(1)
    log = CommLog()                                                    # 要在 DeepSpeed 取函数引用之前包好
    res = run_fsdp(rank, name, log) if name.startswith("fsdp") else run_ds(rank, name == "ds-near", log)
    mine = [(max(t[3] for t in mb["trace"]), [c for c in mb["calls"]]) for mb in res["micro"]]
    everyone = [None] * WORLD
    dist.all_gather_object(everyone, mine)
    if rank == 0:
        _report(name, res)
        print("8 个 rank 的峰值与通信序列", "完全一致" if all(e == everyone[0] for e in everyone) else "不一致")
        with open(out, "w") as f:
            json.dump({"N": N, "scale": SCALE, "live": [[list(t) for t in mb["trace"]] for mb in res["micro"][-1:]]}, f)
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = ["ds-default", "ds-near", "fsdp", "fsdp-defer", "fsdp-keep"]
    ap.add_argument("which", nargs="*", help=" / ".join(names))
    which = ap.parse_args().which or names
    if bad := set(which) - set(names):
        ap.error(f"没有这个实验：{bad}")
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "out"), exist_ok=True)
    for name in which:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(_worker, args=(port, name, os.path.join(here, "out", f"04_06_live_{name}.json")), nprocs=WORLD)


if __name__ == "__main__":
    main()
