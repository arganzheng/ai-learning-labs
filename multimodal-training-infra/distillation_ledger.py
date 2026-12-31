"""《步数蒸馏训练》（多模态训练 08）：DMD2 的前向次数、每卡显存与一维小例子，按公式估算。

算例：Wan2.1-14B，480p 81 帧（latent 21×60×104，32,760 token），每卡一段视频，FSDP，全量重算。
用法：python distillation_ledger.py
"""
import math

GiB = 2**30
CARD_S = 989e12 * 0.4                                   # H100 bf16 稠密峰值 × MFU 0.4
P, P_TOK, L, D, FFN = 14.3e9, 11.954e9, 40, 5120, 13824  # Wan2.1-14B
N, TXT = 21 * 30 * 52, 512
HBM = 80e9 / GiB

LIN = 2 * P_TOK * N
ATT = 4 * L * N * N * D + 4 * L * N * TXT * D
F = LIN + ATT                                            # 一次前向的 FLOPs


def trained():                                           # 前向 + 重算 + 反向 2
    return 4.0


def frozen_through():                                    # 冻结、梯度穿过：线性层 3，attention 4
    return (3 * LIN + 4 * ATT) / F


def cycle(name, critic, student, n_critic):
    total = n_critic * critic + student
    s = F / CARD_S
    print(f"{name:<34} fake {critic:4.1f}F × {n_critic}，学生 {student:4.1f}F，"
          f"合计 {total:5.1f}F = {total * s:4.0f} s，是普通一步的 {total / 4:4.1f} 倍")
    return total


def forwards():
    print(f"一次前向 F = {F / 1e15:.2f} P，attention 占 {ATT / F:.0%}，{F / CARD_S:.2f} s；"
          f"普通训练一步 4F = {4 * F / CARD_S:.1f} s")
    st = 1 + 1 + 2 + 3                                   # 学生前向、fake、教师 ×2、反向（含重算）
    cycle("FastGen，不开 GAN", 1 + trained(), st, 4)
    cycle("FastGen，开 GAN", 1 + 2 + trained(), st - 1 + frozen_through(), 4)
    cycle("FastVideo，加噪真实 latent", 1 + trained(), st, 5)
    cycle("FastVideo，反向模拟（3 步）", 3 + trained(), 2 + st, 5)
    # FastVideo 文档给的 14B：61 帧 448×832、GA 4、SP 4、64 张 H200、3000 步约 52 小时
    n = 16 * 28 * 52
    f = 2 * P_TOK * n + 4 * L * n * n * D + 4 * L * n * TXT * D
    est = 4 * (32 / 5) * f / 4 / CARD_S
    print(f"FastVideo 文档的 14B：按稠密 attention 估一步 {est:.1f} s，文档折合 {52 * 3600 / 3000:.1f} s")


def memory():
    m = lambda b, g: P * b / g / GiB
    block_in = N * D * 2 * L / GiB
    one_block = N * D * (18 + 4 * FFN / D) / GiB
    print(f"激活：{L} 个 block 的输入 {block_in:.1f} GiB，反向时展开一个 block {one_block:.1f} GiB")
    rows = (("普通训练，8 卡", 8, 0, 1, 1, 1), ("DMD，8 卡", 8, 1, 2, 1, 1),
            ("DMD + GAN，8 卡", 8, 1, 2, 2, 1), ("DMD + GAN，16 卡", 16, 1, 2, 2, 1),
            ("Wan2.2 双专家 DMD，8 卡", 8, 1, 2, 1, 2))
    for name, g, teacher, opt, graphs, experts in rows:
        a = teacher * experts * m(2, g)                  # 教师，bf16
        b = opt * experts * m(12, g)                     # fp32 权重 + Adam 两份状态
        c = experts * m(4, g)                            # 梯度，同一时刻只有一个网络有
        d = graphs * block_in + one_block
        s = a + b + c + d
        print(f"{name:<24} 教师 {a:4.1f} + 权重与 Adam {b:4.1f} + 梯度 {c:4.1f} + 激活 {d:4.1f}"
              f" = {s:5.1f} GiB {'放得下' if s < HBM else '放不下'}（{HBM:.1f}）")
    print(f"EMA 每卡再加 {m(4, 8):.1f} GiB（8 卡）；umT5 不分片 {5.68e9 * 2 / GiB:.1f} GiB")
    print(f"checkpoint：普通 {P * 12 / 1e9:.0f} GB，DMD {2 * P * 12 / 1e9:.0f} GB")


def toy(n, rho=0.1, lr=0.2, steps=40):
    """教师的分布是 N(0, 1)，学生输出 m + s·z；fake 每次更新向学生靠近 rho。返回每步的 (m, s)。"""
    m, s, mf, sf = 2.0, 0.5, 2.0, 0.5
    out = [(m, s)]
    for _ in range(steps):
        if n is None:                                    # 只用教师，不减 fake
            gm, gs = -m, -s
        else:
            for _ in range(n):
                mf += rho * (m - mf)
                sf += rho * (s - sf)
            gm, gs = -m + (m - mf) / sf**2, -s + s / sf**2
        m, s = m + lr * gm, s + lr * gs
        out.append((m, s))
    return out


def carry(steps, freq, rank, updates=8):
    """接着上次的轨迹：第 i 次迭代在第 (rank + i − 1) mod K 步，学生只在 freq 的倍数更新。"""
    return [(rank + i * freq - 1) % steps for i in range(1, updates + 1)]


if __name__ == "__main__":
    forwards()
    memory()
    for name, n in (("只用教师", None), ("fake 1 : 学生 1", 1), ("fake 5 : 学生 1", 5)):
        print(name, " ".join(f"{m:.2f}±{s:.2f}" for m, s in toy(n)[::4]))
    for k in (4, 5):
        print(f"{k} 步学生、每 5 次迭代更新一次：gcd = {math.gcd(k, 5)}，"
              + "；".join(f"rank {r} 更新时在第 {carry(k, 5, r)} 步" for r in (0, 1)))
