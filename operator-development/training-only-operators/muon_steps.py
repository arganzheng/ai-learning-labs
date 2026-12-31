"""Muon 一步在一个 2 × 3 的小矩阵上：奇异值、Newton–Schulz 五步、和 AdamW 第一步对照、切到两张卡、一步的运算量。

依赖：torch（CPU 即可）。
运行：python muon_steps.py        # 没有随机数，重跑输出不变

对应文章：《算子开发（12）：融合优化器》第十一章。
"""

import torch

F64 = torch.float64
A, B, C = 3.4445, -4.7750, 2.0315                 # 和 torch.optim.Muon 的默认系数相同
G = torch.tensor([[4.0, 2.0, 1.0], [2.0, 0.6, 0.7]], dtype=F64)


def newton_schulz(g, steps=5, trace=None):
    """返回近似正交化的 g。行数多于列数时先转置，让 gram 矩阵取小的那一边。"""
    tall = g.size(-2) > g.size(-1)
    x = g.mT if tall else g
    x = x / x.norm().clamp(min=1e-7)              # 除以 Frobenius 范数，奇异值都落进 [0, 1]
    if trace is not None:
        trace.append(x)
    for _ in range(steps):
        gram = x @ x.mT                           # 短边 × 短边
        x = A * x + (B * gram + C * gram @ gram) @ x
        if trace is not None:
            trace.append(x)
    return x.mT if tall else x


def rows(m, n=3):
    return [[round(v, n) + 0.0 for v in r] for r in m.tolist()]


def sv(m, n=3):
    return [round(v, n) for v in torch.linalg.svdvals(m).tolist()]


def flops(m, n, steps=5):
    """三次矩阵乘：gram（s·s·l）、gram 的平方（s³）、乘回 x（s·s·l），各算乘加两次。"""
    s, l = min(m, n), max(m, n)
    return steps * 2 * (s * s * l + s**3 + s * s * l)


def main():
    print("== 1. 一个 2 × 3 的梯度 ==")
    print("G        ", rows(G), " 奇异值", sv(G))
    trace = []
    O = newton_schulz(G, trace=trace)
    for k, x in enumerate(trace):
        print(f"第 {k} 步后 ", rows(x), " 奇异值", sv(x))
    p = lambda s: A * s + B * s**3 + C * s**5
    s = torch.linalg.svdvals(trace[0])
    for _ in range(5):
        s = p(s)
    print("只对奇异值套 p(s) 五次：", [round(v, 3) for v in s.tolist()])
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    print("精确的 UVᵀ", rows(U @ Vh))
    print("AdamW 第一步的比值", rows(torch.sign(G), 0))

    print("== 2. 按列切到两张卡（卡 0 拿前 2 列，卡 1 拿第 3 列）==")
    X0 = trace[0]
    parts = [X0[:, :2], X0[:, 2:]]
    print("整个的 gram      ", rows(X0 @ X0.mT, 4))
    print("两张卡各算再相加 ", rows(sum(q @ q.mT for q in parts), 4))
    norm = sum((q**2).sum() for q in (G[:, :2], G[:, 2:])).sqrt()
    xs = [G[:, :2] / norm, G[:, 2:] / norm]
    for _ in range(5):
        gram = sum(q @ q.mT for q in xs)          # 只有这一步要通信：2 × 2
        upd = B * gram + C * gram @ gram
        xs = [A * q + upd @ q for q in xs]
    print(f"每步只对 gram 求和，结果与整个算的最大差 {(torch.cat(xs, 1) - O).abs().max().item():.1e}")
    blockwise = torch.cat([newton_schulz(q) for q in (G[:, :2], G[:, 2:])], 1)
    print("各卡只管自己那片 ", rows(blockwise), f" 最大差 {(blockwise - O).abs().max().item():.2f}")

    print("== 3. Llama 3 8B 一步的运算量（只算隐藏层的矩阵）==")
    layer = {"wq": (4096, 4096), "wk": (1024, 4096), "wv": (1024, 4096), "wo": (4096, 4096),
             "w1": (14336, 4096), "w2": (4096, 14336), "w3": (14336, 4096)}
    one = {k: flops(*v) for k, v in layer.items()}
    for k, v in one.items():
        print(f"  {k} {layer[k]}  {v / 1e12:.2f} T 次")
    total = 32 * sum(one.values())
    n = 32 * sum(a * b for a, b in layer.values())
    print(f"32 层共 {n / 1e9:.2f} G 个参数，{total / 1e15:.2f} P 次；按 989 T 次/秒算 {total / 989e12 * 1e3:.0f} ms")
    print(f"同样这些参数，融合 AdamW 读写 28 字节/个，按 3.35 TB/s 算 {n * 28 / 3.35e12 * 1e3:.0f} ms")


if __name__ == "__main__":
    main()
