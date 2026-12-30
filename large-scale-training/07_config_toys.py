"""《千卡配置与 MFU 调优》小实验。

子命令：
  config    按正文的四步规则枚举 70B / 1024 H100 的候选配置并过滤
  accum     micro-batch × 梯度累积 vs 一次大 batch 的参数最大误差
  recompute 无 / 选择性 / 全量重计算的激活字节与 FLOP 实测比例
"""
import argparse

import torch
import torch.nn as nn

# —— 正文的账本常量（Llama 3 70B，bf16 训练，Megatron fp32 梯度累积）——
L_LAYERS = 80
H = 8192
SEQ = 8192
N_PARAMS = 70.55e9
N_GPUS = 1024
SEQS_PER_STEP = 512           # global batch 4M token / 8192
PER_PARAM_BYTES = 18          # bf16 参数 2 + fp32 梯度 4 + fp32 主参数 4 + m 4 + v 4
ACT_SCALE = 1.2               # Llama 式层的激活系数 40.5 约是标准层 34 的 1.2 倍
OVERHEAD_GB = 8.0             # logits、CUDA context、NCCL buffer、碎片
H100_GB = 80.0


def _act_layer_gb(tp, cp, b=1):
    """一层、一个 micro-batch 的激活：34·s·b·h 字节，TP+SP 与 CP 各切一份。"""
    return 34 * SEQ * b * H / (tp * cp) / 1e9


def _in_flight_layers(pp, m):
    """Megatron 交错 1F1B 下第一个 stage 同时在途的层数（v 取 ≤ 4 且整除每 stage 层数的最大值）。"""
    per_stage = L_LAYERS // pp
    if pp == 1:
        return per_stage, 1
    v = max(x for x in (1, 2, 3, 4) if per_stage % x == 0)
    if v == 1:                                               # 不交错的 1F1B：warmup p − 1 个，稳态再 1 个
        return min(m, pp) * per_stage, v
    chunks = min(m * v, 2 * (pp - 1) + (v - 1) * pp + 1)   # warmup + 1，见 get_pp_rank_microbatches()
    return chunks * per_stage // v, v


def cmd_config(_):
    """TP∈{1,2,4,8} × PP∈{整除 L 的值} × CP∈{1,2} × DP 补满 1024，b = 1。

    过滤：每卡静态状态（ZeRO-1：优化器按 DP×CP 切）+ 在途激活（不重计算）+ 开销 < 80 GB。
    只过滤不打分（正文没给统一的排序口径）。
    """
    rows = []
    for tp in (1, 2, 4, 8):
        for pp in (p for p in (1, 2, 4, 5, 8, 10, 16, 20, 40, 80) if L_LAYERS % p == 0):
            for cp in (1, 2):
                if N_GPUS % (tp * pp * cp):
                    continue
                dp = N_GPUS // (tp * pp * cp)
                if SEQS_PER_STEP % dp:
                    continue
                m = SEQS_PER_STEP // dp
                local = N_PARAMS / (tp * pp)
                static_gb = local * (2 + 4) / 1e9 + local * 12 / (dp * cp) / 1e9
                layers, v = _in_flight_layers(pp, m)
                act_gb = layers * _act_layer_gb(tp, cp) * ACT_SCALE
                total = static_gb + act_gb + OVERHEAD_GB
                rows.append(dict(tp=tp, pp=pp, dp=dp, cp=cp, v=v, m=m, layers=layers,
                                 static=static_gb, act=act_gb, total=total))
    ok = [r for r in rows if r["total"] < H100_GB]
    ok.sort(key=lambda r: (r["total"], -r["dp"]))
    print(f"70B / {N_GPUS} H100，L={L_LAYERS}，b=1，过滤口径：static + 在途激活（不重计算，×{ACT_SCALE}）+ {OVERHEAD_GB:.0f} GB 开销 < {H100_GB:.0f} GB")
    print(f"{'tp':>3} {'pp':>3} {'dp':>4} {'cp':>3} {'v':>2} {'m':>4} {'layers':>6} | {'static GB':>9} {'act GB':>7} {'total GB':>8}")
    for r in ok:
        key = (r["tp"], r["pp"], r["dp"], r["cp"])
        mark = {(8, 4, 32, 1): "  <- 候选 A", (8, 2, 64, 1): "  <- 候选 B"}.get(key, "")
        print(f"{r['tp']:>3} {r['pp']:>3} {r['dp']:>4} {r['cp']:>3} {r['v']:>2} {r['m']:>4} {r['layers']:>6} | "
              f"{r['static']:>9.1f} {r['act']:>7.1f} {r['total']:>8.1f}{mark}")
    c = next(r for r in rows if (r["tp"], r["pp"], r["cp"]) == (8, 1, 1))
    print(f"\n通过过滤 {len(ok)}/{len(rows)} 组；TP8/PP1/DP128（候选 C）{c['total']:.1f} GB 越界")
    for name, tp, pp in (("A", 8, 4), ("B", 8, 2)):
        r = next(x for x in rows if (x["tp"], x["pp"], x["cp"]) == (tp, pp, 1))
        layers, _ = _in_flight_layers(pp, r["m"] // 2)
        b2 = r["static"] + layers * _act_layer_gb(tp, 1, b=2) * ACT_SCALE + OVERHEAD_GB
        print(f"b=2 时候选 {name}：m={r['m'] // 2}，在途 {layers} 层，总计 {b2:.1f} GB")


def _model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))


def cmd_accum(_):
    """同一份数据：b=1 逐条累积 16 步 vs b=16 一次大 batch，比较参数。"""
    torch.manual_seed(7)
    x = torch.randn(16, 64)
    y = torch.randn(16, 64)
    # 一次大 batch
    m1 = _model()
    opt1 = torch.optim.SGD(m1.parameters(), lr=0.01)
    loss1 = nn.functional.mse_loss(m1(x), y)
    loss1.backward()
    opt1.step()
    # micro-batch × 梯度累积：loss 要按累积步数平均
    m2 = _model()
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.01)
    for i in range(16):
        l = nn.functional.mse_loss(m2(x[i:i + 1]), y[i:i + 1]) / 16  # 平均，否则梯度大 16 倍
        l.backward()
    opt2.step()
    err = max((p1 - p2).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
    print(f"一次 b=16 大 batch 的 loss = {loss1.item():.6f}")
    print("micro-batch × 16 累积：每步 loss/16 累加梯度，再一次 opt.step()")
    print(f"两种走法参数最大误差 = {err:.2e}（只有浮点累加顺序的差别）")
    print("注意：不除 16 的话梯度是均值的 16 倍——累积里 loss 必须按步数平均")


class _Block(nn.Module):
    """一个标准 Transformer 层：LayerNorm、朴素注意力（分数矩阵物化，全 mask）、4h GELU MLP。"""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.selective = False

    def core_attn(self, q, k, v):          # Megatron 的 core_attn：QK^T、softmax、PV
        p = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        return p @ v

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.selective:
            a = checkpoint(self.core_attn, q, k, v, use_reentrant=False)
        else:
            a = self.core_attn(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, s, d))
        return x + self.fc2(nn.functional.gelu(self.fc1(self.ln2(x))))


def cmd_recompute(_):
    """三种重计算的实测：saved_tensors_hooks 量激活字节，FlopCounterMode 量 FLOP。

    s = h = 512：全 mask 下注意力两个矩阵乘法的前向是每 token 4sh，整层前向加反向是
    72h² + 12sh，选择性重计算多出 4sh / 84h² ≈ 4.8%；因果 mask 下减半为 2.4%。
    """
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(0)
    d, s = 512, 512
    block = _Block(d, heads=8)
    x = torch.randn(4, s, d, requires_grad=True)
    y = torch.randn(4, s, d)
    seen = {}

    def pack(t):
        seen.setdefault(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        return t
    hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)

    def run(mode, early_stop):
        seen.clear()
        block.selective = mode == "selective"
        fwd = (lambda inp: checkpoint(block, inp, use_reentrant=False)) if mode == "full" else block
        with hooks, FlopCounterMode(display=False) as fc, set_checkpoint_early_stop(early_stop):
            nn.functional.mse_loss(fwd(x), y).backward()
        return sum(seen.values()), fc.get_total_flops()

    base_b, base_f = run("none", False)
    print(f"{'none':>9}: 反向期保存的激活 {base_b/2**20:6.1f} MiB（100.0%），FLOP {base_f/1e9:6.2f} G（100.0%）")
    for mode in ("selective", "full"):
        for early_stop in (False, True):
            b, f = run(mode, early_stop)
            tag = "early stop" if early_stop else "整段重放"
            print(f"{mode:>9}: 反向期保存的激活 {b/2**20:6.1f} MiB（{b/base_b*100:5.1f}%），"
                  f"FLOP {f/1e9:6.2f} G（{f/base_f*100:5.1f}%）  {tag}")
    print("\n注：激活按存储去重（同一份存储只计一次）。朴素注意力把 softmax 输出 [b, a, s, s] 存下来，")
    print("选择性重计算省的就是它。整段重放对应 Megatron 的 checkpoint；PyTorch 非重入 checkpoint")
    print("默认 early stop，反向需要的张量一凑齐就停，最后的 PV、fc2 不再重算。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all",
                    choices=["all", "config", "accum", "recompute"])
    a = ap.parse_args()
    if a.cmd in ("all", "config"):
        print("===== config ====="); cmd_config(a)
    if a.cmd in ("all", "accum"):
        print("\n===== accum ====="); cmd_accum(a)
    if a.cmd in ("all", "recompute"):
        print("\n===== recompute ====="); cmd_recompute(a)


if __name__ == "__main__":
    main()
