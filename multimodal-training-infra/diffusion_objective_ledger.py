"""《扩散训练目标对系统的影响》（多模态训练 06）：时间步分布、loss 加权、EMA 与 bf16 时间步的账，按公式估算。

改 PARAMS、GPUS、STEP_S 与两个带宽，换成自己的模型和卡。STEP_S 是整组卡一步的秒数，不是单卡的。
用法：python diffusion_objective_ledger.py
"""
import math
import random
import struct

GiB = 2**30
PARAMS, GPUS, STEP_S = 11.9e9, 8, 3.78   # DiT 参数量、FSDP 卡数、一步秒数
HBM, PCIE = 3.35e12, 50e9                # H100 HBM 峰值带宽；PCIe 有效带宽，单向
rng = random.Random(0)


def shift(u, s):
    return s * u / (1 + (s - 1) * u)


def logit_normal(m, std):
    return 1 / (1 + math.exp(-rng.gauss(m, std)))


def mode(scale=1.29):
    u = rng.random()
    y = 1 - u - scale * (math.cos(math.pi * u / 2) ** 2 - 1 + u)
    return min(1.0, max(0.0, y))


def mixed(base, ratio, s):
    """Megatron-Bridge：以 ratio 的概率改用均匀，再 shift。"""
    u = rng.random() if rng.random() < ratio else base()
    return shift(u, s)


SCHEMES = {
    "均匀": lambda: rng.random(),
    "logit-normal(0, 1)": lambda: logit_normal(0, 1),
    "mode 1.29": mode,
    "MB FLUX": lambda: mixed(lambda: logit_normal(0, 1), 0.1, 1.0),
    "MB Wan 预训练": lambda: mixed(lambda: logit_normal(0, 1.5), 0.2, 2.5),
    "MB Wan 微调": lambda: shift(rng.random(), 3.0),
}


def sigma_table(n=200_000):
    print("取法                  P(σ<0.1)  P(σ>0.9)  中位数")
    for name, draw in SCHEMES.items():
        xs = sorted(draw() for _ in range(n))
        lo = sum(x < 0.1 for x in xs) / n
        hi = sum(x > 0.9 for x in xs) / n
        print(f"{name:<20} {lo:8.3f} {hi:9.3f} {xs[n // 2]:7.3f}")


def kish(ws):
    s = sum(ws)
    s2 = sum(w * w for w in ws)
    return s * s / s2


def weight_table(batch=256):
    grid = [k / 1000 for k in range(1, 1001)]           # 1000 档等距 σ
    wan = [SCHEMES["MB Wan 预训练"]() for _ in range(200_000)]
    rows = {
        "sigma_sqrt": [1 / x**2 for x in grid],
        "cosmap": [2 / (math.pi * (1 - 2 * x + 2 * x * x)) for x in grid],
        "1 + 2.5σ（Wan 预训练）": [1 + 2.5 * x for x in wan],
    }
    for name, ws in rows.items():
        r = kish(ws) / len(ws)
        print(f"{name:<24} B_eff/B = {r:.4f}，batch {batch} → {batch * r:.1f}")


def ema_table():
    full = PARAMS * 4
    shard = full / GPUS
    print(f"EMA 影子：完整 {full / GiB:.1f} GiB，分片 {shard / GiB:.2f} GiB")
    ways = (("_foreach_lerp_", 12), ("diffusers foreach", 24),
            ("diffusers 逐张量", 32))
    for name, bpp in ways:
        t1 = PARAMS / GPUS * bpp / HBM
        print(f"  {name:<18} 分片 {t1 * 1e3:5.1f} ms（{t1 / STEP_S:.2%}），"
              f"不分片 {t1 * GPUS * 1e3:5.0f} ms（{t1 * GPUS / STEP_S:.1%}）")
    for name, size in (("分片", shard), ("完整", full)):
        t = 2 * size / PCIE
        print(f"  offload 往返（{name}）{t:.3f} s，占一步 {t / STEP_S:.1%}")
    print(f"  checkpoint：{PARAMS * 12 / GiB:.0f} → {PARAMS * 16 / GiB:.0f} GiB")
    for s in (10_000, 30_000, 89_990):
        d = min((1 + s) / (10 + s), 0.9999)
        print(f"  第 {s} 步：衰减 {d:.5f}，窗口约 {1 / (1 - d):.0f} 步")


def bf16(x):
    """fp32 → bf16，就近舍入到偶数。"""
    a = struct.unpack("<I", struct.pack("<f", x))[0]
    a = ((a + 0x7FFF + ((a >> 16) & 1)) >> 16) << 16
    return struct.unpack("<f", struct.pack("<I", a))[0]


def bf16_table():
    vals = {bf16(k / 1_000_000) for k in range(500_000, 1_000_000)} - {1.0}
    print(f"[0.5, 1) 里的 bf16 值：{len(vals)} 个；0.997 → {bf16(0.997)}")
    ints = {bf16(float(k)) for k in range(1001)}
    print(f"0–1000 的整数时间步转 bf16 后：{len(ints)} 个不同的值")


if __name__ == "__main__":
    sigma_table()
    weight_table()
    ema_table()
    bf16_table()
