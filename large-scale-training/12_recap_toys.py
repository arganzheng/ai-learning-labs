"""《系列总结与通关自测》toy：按各篇的公式从第一性原理重算必记表数字。

  python 12_recap_toys.py ledger   # 每项：重算值 vs 文中值，标 OK / MISMATCH
"""
import math

N_70 = 70.55e9      # 70B（字节账用，与《状态解剖》《分布式 checkpoint》一致）
N_70F = 69.5e9      # 70B（FLOP 账用，与《状态解剖》的 449 GFLOP 一致）
N_405 = 405.85e9
S, B, H, L = 8192, 1, 8192, 80

checks = []


def check(name, got, stated, fmt="{:.3f}", tol=0.02):
    ok = abs(got - stated) / max(abs(stated), 1e-9) < tol
    checks.append((name, fmt.format(got), stated, "OK" if ok else "MISMATCH"))


# ---- 状态解剖：两本账 ----
check("常驻 16N，405B（TB）", 16 * N_405 / 1e12, 6.49)
check("常驻 18N，405B（TB）", 18 * N_405 / 1e12, 7.3)
check("常驻 16N，70B（TB）", 16 * N_70 / 1e12, 1.13)
check("落盘 14N，405B（TB）", 14 * N_405 / 1e12, 5.7)
check("落盘 12N，70B（GB）", 12 * N_70 / 1e9, 847)
check("激活 34sbh，70B 每层（GB）", 34 * S * B * H / 1e9, 2.28)
flop_tok = 6 * N_70F + 6 * L * S * H
check("每 token 6N+6Lsh，70B（GFLOP）", flop_tok / 1e9, 449)
# 吞吐账用同一个 6N+6Lsh（因果 mask）；global batch 512 条 × 8192
t_min = 512 * S * flop_tok / (1024 * 989e12)
check("理论 step 下限（s）", t_min, 1.86, tol=0.005)
check("42% MFU 的 step 时间（s）", t_min / 0.42, 4.43, tol=0.005)

# ---- 并行策略、千卡配置：气泡 ----
check("候选 A 气泡 (p-1)/(vm)，p=4 v=4 m=16（%）",
      (4 - 1) / (4 * 16) * 100, 4.7)
check("候选 B 气泡 (p-1)/(vm)，p=2 v=4 m=8（%）",
      (2 - 1) / (4 * 8) * 100, 3.1)
check("405B 非交错气泡 (p-1)/m，p=16 m=16（%）",
      (16 - 1) / 16 * 100, 94)

# ---- 千卡配置（上）：在途激活、每卡显存、DP 与 FSDP 的通信 ----
ACT = 34 * S * B * H / 8 * 1.2          # TP8 + SP，Llama 式层 ×1.2


def in_flight(p, v):
    """Megatron 交错 1F1B 第一个 stage 在途的层数：warmup chunk 数 + 1，每个 chunk L/(pv) 层。"""
    return (2 * (p - 1) + (v - 1) * p + 1) * L // (p * v)


for name, p, d, layers, act, total, dp in (("A", 4, 32, 95, 32.5, 55, 13.2),
                                           ("B", 2, 64, 90, 30.8, 66, 26.5)):
    n = N_70 / 8 / p
    a = in_flight(p, 4) * ACT / 1e9
    check(f"候选 {name} 在途层数", in_flight(p, 4), layers)
    check(f"候选 {name} 在途激活（GB）", a, act)
    check(f"候选 {name} 每卡显存（GB）", (6 * n + 12 * n / d) / 1e9 + a + 8, total)
    check(f"候选 {name} DP 通信，fp32 归约（GB）", 6 * n / 1e9, dp)
check("FSDP128 默认档，m=4（GB）", 4 * (2 + 2 + 4) * N_70 / 8 / 1e9, 282)
check("FSDP128 只取一次、归约一次（GB）", (2 + 4) * N_70 / 8 / 1e9, 53)

# ---- 分布式 checkpoint：Young 公式 ----
M = 50000 * 3600 / 16384      # 单卡 MTBF 5 万小时，16K 卡；全系列共用的口径
for delta, t_stated, w_stated in ((1140, 83, 46), (300, 43, 23), (57, 18.7, 10.2),
                                  (11, 8.2, 4.5), (6, 6.1, 3.3), (2, 3.5, 1.9)):
    t = math.sqrt(2 * delta * M) / 60
    w = math.sqrt(2 * delta / M) * 100
    check(f"τ_opt，M=3.05h δ={delta}s（min）", t, t_stated)
    check(f"最小浪费，δ={delta}s（%）", w, w_stated)

# ---- 容错与弹性（上）：五项公式，单卡 MTBF 5 万小时 ----
M1, M16 = 50000 * 3600 / 1024, 50000 * 3600 / 16384  # s


def G(h, t_hang, Tr, Tl, delta, m=M16):
    """h 是要等满超时的 hang 占故障的比例，其余故障 5 s 内发现；τ 取 Young 最优。"""
    td = h * t_hang + (1 - h) * 5
    tau = math.sqrt(2 * delta * m)
    return (1 - (td + Tr + Tl + tau / 2) / m) / (1 + delta / tau) * 100


for name, a, lo, hi in (("A 同步、慢存储", (600, 300, 120, 300), 70.8, 75.6),
                        ("B 异步", (600, 300, 120, 10), 86.7, 92.0),
                        ("C 异步+快检测+热备节点", (120, 180, 60, 10), 92.6, 93.6)):
    check(f"G 场景 {name}，16K 卡，全是 hang（%）", G(1, *a), lo, tol=0.002)
    check(f"G 场景 {name}，16K 卡，没有 hang（%）", G(0, *a), hi, tol=0.002)
check("1024 卡 τ_opt，δ=10s（min）", math.sqrt(2 * 10 * M1) / 60, 31)
check("G 场景 C，1024 卡，全是 hang（%）", G(1, 120, 180, 60, 10, M1), 98.7, tol=0.002)

# ---- 可观测与运维：成本 ----
check("1 个 MFU 点 = 30 天 / 42（天）", 30 / 42, 0.71)
check("1 个 MFU 点 = 0.714 天 × 1024 卡 × $2.5/h（美元）",
      30 / 42 * 1024 * 2.5 * 24, 43750)
check("1024 卡一天（万美元）", 1024 * 2.5 * 24 / 1e4, 6.1)
check("告警+runbook 每次省 30 min（GPU 小时）", 0.5 * 1024, 512)
check("告警+runbook，1024 卡每月上限（万美元）", 512 * 2.5 * 30 * 86400 / M1 / 1e4, 1.9)
check("告警+runbook，16K 卡每月上限（万美元）",
      0.5 * 16384 * 2.5 * 30 * 86400 / M16 / 1e4, 480)


def cmd_ledger():
    print("必记数字的重算（公式来自对应各篇，值来自总结表）：\n")
    for name, got, stated, tag in checks:
        print(f"  [{tag:>8}] {name}：重算 {got} vs 文中 {stated}")
    bad = [c for c in checks if c[3] != "OK"]
    print(f"\n{len(checks) - len(bad)}/{len(checks)} 项一致",
          f"{'；MISMATCH：' + '，'.join(c[0] for c in bad) if bad else ''}")


if __name__ == "__main__":
    cmd_ledger()
