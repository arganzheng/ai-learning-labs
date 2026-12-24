"""《算子开发（13）：FP8 训练算子》各张图里的数值。全部用真实的 E4M3 舍入（torch.float8_e4m3fn）。

依赖：torch（CPU 即可）。版本要求：在 PyTorch 2.2.2 上跑过。运行：python fp8_steps.py
"""

import torch

from fp8_scaling_recipes import FP8_MAX, cast_e4m3, qdq_1d, qdq_mxfp8, qdq_per_tensor, scale_from_amax


def r(t, n=4):
    return [round(v, n) for v in t.flatten().tolist()]


if __name__ == "__main__":
    print("== 1. 不乘 scale，直接转 E4M3 ==")
    w = torch.tensor([0.013, -0.004, 0.0021, 0.0005])
    s = scale_from_amax(w.abs().max(), pow2=False)
    print("  直接转    ", r(cast_e4m3(w), 6), "\n  乘 scale 再转", r(w * s, 2), r(cast_e4m3(w * s)), r(cast_e4m3(w * s) / s, 6), " scale", round(s.item(), 1))
    print("== 2. 一次 FP8 矩阵乘：两个 scale 怎样除回来 ==")
    x, k = torch.tensor([0.5, 1.9, -3.0]), torch.tensor([0.2, -0.1, 0.4])
    sx, sk = FP8_MAX / x.abs().max(), FP8_MAX / k.abs().max()
    qx, qk = cast_e4m3(x * sx), cast_e4m3(k * sk)
    print("  x 的 FP8", r(qx), " w 的 FP8", r(qk), " scale", round(sx.item(), 2), round(sk.item(), 2))
    print("  FP8 点积", (qx * qk).sum().item(), " 除回", round(((qx * qk).sum() / (sx * sk)).item(), 4), " 真值", round((x * k).sum().item(), 4))
    print("== 3. delayed scaling 走 4 步，历史长 4 取最大 ==")
    hist, scale = torch.zeros(4), torch.tensor(1.0)
    for t, v in enumerate(([2.0, 0.1, -0.3], [-2.5, 1.0, 0.2], [1.6, -0.4, 0.8], [0.5, 1.9, -3.0]), 1):
        v = torch.tensor(v)
        used, q = scale.item(), qdq_per_tensor(v, scale)
        hist[0] = v.abs().max()
        before = r(hist)
        scale = FP8_MAX / hist.max()
        hist = torch.roll(hist, -1, 0)
        hist[0] = 0
        print(f"  第 {t} 步 用 {used:.2f} 量化后 {r(q)} 写入后 {before} 新 scale {scale.item():.2f} 滚动后 {r(hist)}")
    print("== 4. 第 4 步，三种 scale ==")
    v = torch.tensor([0.5, 1.9, -3.0])
    for n, s in (("delayed 取最大", 179.2), ("delayed 取最近", 280.0), ("current", FP8_MAX / 3.0), ("current 取 2 的幂", 128.0)):
        print(f"  {n} scale {s:.2f}", "乘后", r(v * s, 1), "E4M3", r(cast_e4m3(v * s)), "还原", r(qdq_per_tensor(v, torch.tensor(s))))
    print("== 5. 前 4 个普通、后 4 个很小 ==")
    v = torch.tensor([[0.5, 1.9, -3.0, 0.2, 2e-5, -1.2e-5, 6e-6, 1.5e-5]])
    print("  一个 scale 128：", [f"{a:.3g}" for a in qdq_per_tensor(v, torch.tensor(128.0)).flatten().tolist()])
    q, sc = qdq_1d(v, 4)
    print("  每 4 个一块：", [f"{a:.4g}" for a in q.flatten().tolist()], sc.tolist())
    print("  E8M0 字节：", qdq_mxfp8(v, 4)[1].tolist())
    print("== 6. 重计算：第二遍用了新 scale ==")
    v = torch.tensor([0.5, 1.9, -3.0])
    print("  第一遍 179.2：", r(qdq_per_tensor(v, torch.tensor(179.2))), " 第二遍 149.33：", r(qdq_per_tensor(v, FP8_MAX / torch.tensor(3.0))))
    print("== 7. 两张卡各自的 amax ==")
    a, b = torch.tensor([0.7, 2.5]), torch.tensor([-4.0, 1.3])
    for n, sa, sb in (("各用各的", FP8_MAX / 2.5, FP8_MAX / 4.0), ("归约后", 112.0, 112.0)):
        print(f"  {n}: 卡 0 {r(cast_e4m3(a * sa))} scale {sa:.1f}  卡 1 {r(cast_e4m3(b * sb))} scale {sb:.1f}")
    print("== 8. 行方向、列方向分块（2 × 2 一块的 4 × 4 权重，1 × 2 的块）==")
    m = torch.tensor([[0.5, -0.25, 0.01, 0.02], [1.0, 0.75, -0.03, 0.005], [-6.0, 2.0, 0.1, -0.2], [0.3, 0.6, 0.05, 0.4]])
    print("  按行 1x2 的 amax", m.view(4, 2, 2).abs().amax(-1).tolist())
    print("  按列 2x1 的 amax", m.t().reshape(4, 2, 2).abs().amax(-1).tolist())
    print("  2x2 的 amax", m.view(2, 2, 2, 2).abs().amax((1, 3)).tolist())
