#!/usr/bin/env python3
"""train-ledger/mfu_breakdown.py — 把一个 step 的 torch.profiler trace 按七项 MFU 损失分桶。

用法：python mfu_breakdown.py --ideal-s 1.86 --trace rank0.json [--trace rank3.json ...]
  --ideal-s   模型 FLOP / 标称峰值 得到的理论计算时间（秒）；由 ledger.flops 算出后传入
  第一个 --trace 是被分析的 rank，其余 rank 只用来比计算时长（同一个 stage 的 rank）
适用条件：eager 模式的 trace（CUDA graph 关）；kernel 与 cudaLaunchKernel 带 correlation id；
  CPU 侧有 autograd::engine::evaluate_function 事件。只统计第一个完整的 ProfilerStep 区间。
分桶（单位：秒；七项加 ideal 正好等于 step 时间）：
  bubble        无计算并行的 p2p(SendRecv) 时间
  comm_exposed  无计算、无 p2p 并行的集合通信时间，扣掉 straggler 那部分
  recompute     反向里发射的 GEMM 时间 − 2 × 前向里发射的 GEMM 时间（正值部分）
                + 反向里发射的注意力前向 kernel（名字含 fwd / fprop）时间
  data_wait     GPU 全空 ∩ CPU 处于 DataLoader.__next__
  kernel_eff    计算 kernel 并集时长 − ideal_s − recompute
  cpu_launch    GPU 全空、且不在 DataLoader 中
  straggler     本 rank 在集合通信里等最慢 rank 的时间：min(各 rank 计算时长 max − 本 rank, comm_exposed)
"""
import argparse, json
from bisect import bisect_right

GEMM = ("gemm", "cutlass", "nvjet", "Cijk", "xmma", "sm90_", "wgmma")
ATTN = ("flash", "fmha", "attention", "sdpa")
ATTN_FWD = ("fwd", "fprop", "forward")
BWD = "autograd::engine::evaluate_function"

def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def total(iv): return sum(e - s for s, e in iv)

def subtract(a, b):
    """区间集合 a 减去 b（两者都已 union 过）。"""
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e: continue
            if bs > cur: out.append([cur, bs])
            cur = max(cur, be)
            if cur >= e: break
        if cur < e: out.append([cur, e])
    return out

def intersect(a, b): return subtract(a, subtract(a, b))

def load_step(path):
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if str(e.get("name", "")).startswith("ProfilerStep#")),
                   key=lambda e: e["ts"])
    if not steps: raise SystemExit(f"{path}: no ProfilerStep annotation")
    t0, t1 = steps[0]["ts"], steps[0]["ts"] + steps[0]["dur"]
    return t0, t1, ev

def phase_of_kernels(kern, ev):
    """按 correlation id 找到发射这个 kernel 的 CPU 调用，看它是否落在同一线程的 autograd 反向节点里。"""
    launch = {e["args"]["correlation"]: e for e in ev
              if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
    bwd = {}
    for e in ev:
        if e.get("cat") == "cpu_op" and e["name"].startswith(BWD):
            bwd.setdefault((e["pid"], e["tid"]), []).append((e["ts"], e["ts"] + e["dur"]))
    for k in bwd: bwd[k] = union(bwd[k])
    starts = {k: [s for s, _ in v] for k, v in bwd.items()}
    phase, unmatched = {}, 0
    for k in kern:
        l = launch.get(k.get("args", {}).get("correlation"))
        if l is None: unmatched += 1; continue
        key = (l["pid"], l["tid"]); iv = bwd.get(key, [])
        i = bisect_right(starts.get(key, []), l["ts"]) - 1
        phase[id(k)] = "bwd" if i >= 0 and l["ts"] < iv[i][1] else "fwd"
    return phase, unmatched, bool(bwd)

def classify(t0, t1, ev):
    us = lambda e: [max(e["ts"], t0), min(e["ts"] + e["dur"], t1)]
    inside = [e for e in ev if e["ts"] < t1 and e["ts"] + e.get("dur", 0) > t0 and e.get("dur", 0) > 0]
    kern = [e for e in inside if e.get("cat") == "kernel"]
    nccl = [e for e in kern if "nccl" in e["name"].lower()]
    p2p = [e for e in nccl if "Send" in e["name"] or "Recv" in e["name"]]
    coll = [e for e in nccl if e not in p2p]
    comp = [e for e in kern if e not in nccl]
    gemm = [e for e in comp if any(k in e["name"] for k in GEMM)]
    attn = [e for e in comp if any(k in e["name"].lower() for k in ATTN)]
    comp_u, p2p_u, coll_u = union(map(us, comp)), union(map(us, p2p)), union(map(us, coll))
    idle_u = subtract([[t0, t1]], union(comp_u + p2p_u + coll_u))
    cpu = [e for e in inside if e.get("cat") in ("cpu_op", "user_annotation", "python_function")]
    loader_u = union([us(e) for e in cpu if "DataLoader" in e["name"] or "__next__" in e["name"]])
    phase, unmatched, has_bwd = phase_of_kernels(comp, ev)
    fwd_mm = sum(e["dur"] for e in gemm if phase.get(id(e)) == "fwd")
    bwd_mm = sum(e["dur"] for e in gemm if phase.get(id(e)) == "bwd")
    attn_rec = sum(e["dur"] for e in attn if phase.get(id(e)) == "bwd"
                   and any(k in e["name"].lower() for k in ATTN_FWD))
    r = {"step_s": (t1 - t0) / 1e6, "compute_s": total(comp_u) / 1e6,
         "gemm_s": sum(e["dur"] for e in gemm) / 1e6, "attn_s": sum(e["dur"] for e in attn) / 1e6,
         "bubble": total(subtract(p2p_u, comp_u)) / 1e6,
         "comm_exposed": total(subtract(coll_u, union(comp_u + p2p_u))) / 1e6,
         "recompute": (max(0.0, bwd_mm - 2 * fwd_mm) + attn_rec) / 1e6 if has_bwd else 0.0,
         "data_wait": total(intersect(idle_u, loader_u)) / 1e6,
         "cpu_launch": total(subtract(idle_u, loader_u)) / 1e6,
         "n_kernels": len(comp), "unmatched": unmatched, "has_bwd": has_bwd}
    return r

def breakdown(paths, ideal_s):
    rs = [classify(*load_step(p)) for p in paths]
    r = rs[0]
    wait = max(x["compute_s"] for x in rs) - r["compute_s"]
    straggler = min(max(0.0, wait), r["comm_exposed"])
    rows = [("1 bubble (p2p only)", r["bubble"]), ("2 comm exposed", r["comm_exposed"] - straggler),
            ("3 recompute", r["recompute"]), ("4 data wait", r["data_wait"]),
            ("5 kernel efficiency", r["compute_s"] - ideal_s - r["recompute"]),
            ("6 cpu launch / idle", r["cpu_launch"]), ("7 straggler (multi-rank)", straggler)]
    return r, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", required=True)
    ap.add_argument("--ideal-s", type=float, required=True, help="model FLOPs / nominal peak, seconds")
    a = ap.parse_args()
    r, rows = breakdown(a.trace, a.ideal_s)
    print(f"step {r['step_s']:.3f}s  ideal {a.ideal_s:.3f}s  MFU {100*a.ideal_s/r['step_s']:.1f}%  "
          f"kernels {r['n_kernels']}  gemm {r['gemm_s']:.3f}s attn {r['attn_s']:.3f}s")
    if not r["has_bwd"]: print("  warning: no autograd::engine events (CUDA graph on?) -> recompute not measured")
    if r["unmatched"]: print(f"  warning: {r['unmatched']} kernels without a matching launch (no correlation id)")
    for name, v in rows:
        print(f"  {name:<28} {v:7.3f} s   {100*v/r['step_s']:5.1f}% of step   {100*v*a.ideal_s/r['step_s']**2:5.2f} MFU pts")
    acct = a.ideal_s + sum(v for _, v in rows)
    print(f"  ideal + seven = {acct:.3f}s of {r['step_s']:.3f}s step")

if __name__ == "__main__":
    main()
