"""scaled_mm 的最小实现：int8 的 W8A8 与 FP8（E4M3）的 W8A8。

依赖：只要 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU 和其他包。
运行：python scaled_mm.py（几秒钟；随机种子固定为 0，重跑输出不变）
输出：先是第二章 int8 与 FP8 的手算例子，再是第三章 K=256、N=64 那一层的两个误差，
      最后是同一粒度下激活有无异常值的对照。

对应文章：《算子开发（03）：低比特线性层》第二、三章。
"""

import torch
import torch.nn.functional as F


# ---------- int8 ----------

def quant_int8(t: torch.Tensor, dim: int):
    """沿 dim 取 absmax，每一行（或每一列）一个 scale；返回 int8 整数和 scale。"""
    scale = t.abs().amax(dim=dim, keepdim=True) / 127
    q = torch.round(t / scale).clamp(-127, 127).to(torch.int32)
    return q, scale


def scaled_mm_int8(x_q, w_q, x_scale, w_scale):
    """x_q [M, K]、w_q [N, K] 是整数；x_scale [M, 1]、w_scale [N, 1]。"""
    acc = x_q @ w_q.t()  # int32 累加，没有舍入误差
    return acc.to(torch.float32) * x_scale * w_scale.t()


# ---------- FP8 E4M3 ----------

def e4m3_table() -> torch.Tensor:
    """E4M3 能表示的全部非负数，升序。1 位符号、4 位指数（偏置 7）、3 位尾数。"""
    vals = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # 这个编码是 NaN
            if e == 0:
                vals.append(m / 8 * 2.0**-6)  # 次正规数
            else:
                vals.append((1 + m / 8) * 2.0 ** (e - 7))
    return torch.tensor(vals)


E4M3 = e4m3_table()  # 127 个数，最大 448


def round_to_e4m3(t: torch.Tensor) -> torch.Tensor:
    """把每个数舍入到最近的 E4M3 可表示值（返回的仍是 float32，值在表里）。"""
    a = t.abs().clamp(max=E4M3[-1].item())
    hi = torch.bucketize(a, E4M3).clamp(max=len(E4M3) - 1)
    lo = (hi - 1).clamp(min=0)
    pick_hi = (E4M3[hi] - a) < (a - E4M3[lo])
    return torch.where(pick_hi, E4M3[hi], E4M3[lo]) * t.sign()


def quant_fp8(t: torch.Tensor):
    """整个张量一个 scale：把 absmax 映射到 448。"""
    scale = t.abs().max() / 448
    return round_to_e4m3(t / scale), scale


def scaled_mm_fp8(x_q, w_q, x_scale, w_scale):
    return (x_q @ w_q.t()) * x_scale * w_scale


def hand_example():
    print("== 手算例子：4 个权重，4 个激活 ==")
    w = torch.tensor([[0.50, -1.27, 0.25, 0.80]])  # [N=1, K=4]
    x = torch.tensor([[2.0, -0.5, 1.2, 0.3]])  # [M=1, K=4]
    print("精确结果        =", round(F.linear(x, w).item(), 4))

    w_q, w_s = quant_int8(w, dim=1)
    x_q, x_s = quant_int8(x, dim=1)
    print("int8 w_q        =", w_q.flatten().tolist(), "scale", round(w_s.item(), 6))
    print("int8 x_q        =", x_q.flatten().tolist(), "scale", round(x_s.item(), 6))
    print("int8 整数累加   =", (x_q @ w_q.t()).item())
    print("int8 结果       =", round(scaled_mm_int8(x_q, w_q, x_s, w_s).item(), 4))

    w_f, w_fs = quant_fp8(w)
    print("fp8 w / scale   =", [round(v, 2) for v in (w / w_fs).flatten().tolist()])
    print("fp8 舍入后      =", w_f.flatten().tolist(), "scale", round(w_fs.item(), 8))
    print("fp8 解回的权重  =", [round(v, 4) for v in (w_f * w_fs).flatten().tolist()])


def layer_example():
    print("== 一个 K=256, N=64 的层 ==")
    torch.manual_seed(0)
    M, K, N = 4, 256, 64
    weight = torch.randn(N, K) * 0.05
    x = torch.randn(M, K)
    ref = F.linear(x, weight)

    w_q, w_s = quant_int8(weight, dim=1)  # 每个输出通道一个 scale
    x_q, x_s = quant_int8(x, dim=1)  # 每个 token 一个 scale（动态）
    out = scaled_mm_int8(x_q, w_q, x_s, w_s)
    print("int8 W8A8 平均相对误差:", round(((out - ref).abs().mean() / ref.abs().mean()).item(), 4))

    w_f, w_fs = quant_fp8(weight)  # 整个权重一个 scale
    x_f, x_fs = quant_fp8(x)  # 整个激活一个 scale
    out = scaled_mm_fp8(x_f, w_f, x_fs, w_fs)
    print("fp8  W8A8 平均相对误差:", round(((out - ref).abs().mean() / ref.abs().mean()).item(), 4))
    print("E4M3 表项数 / 最大值  :", len(E4M3), E4M3[-1].item())


def quant_int8_tensor(t: torch.Tensor):
    """整个张量一个 scale 的 int8，和 quant_fp8 同一粒度。"""
    scale = t.abs().max() / 127
    return torch.round(t / scale).clamp(-127, 127), scale


def outlier_example():
    """同一粒度（整个张量一个 scale）下，激活有无异常值时 int8 与 FP8 的误差。"""
    print("== 对照：激活有无异常值（两种格式都是整个张量一个 scale） ==")
    torch.manual_seed(0)
    M, K, N = 4, 256, 64
    weight = torch.randn(N, K) * 0.05
    x_plain = torch.randn(M, K)
    x_outlier = x_plain.clone()
    x_outlier[:, :2] *= 50  # 256 个通道里有 2 个比其余大 50 倍

    def rel(out, ref):
        return round(((out - ref).abs().mean() / ref.abs().mean()).item(), 4)

    for name, x in [("无异常值", x_plain), ("有异常值", x_outlier)]:
        ref = F.linear(x, weight)
        w_i, w_is = quant_int8_tensor(weight)
        x_i, x_is = quant_int8_tensor(x)
        out_i = (x_i @ w_i.t()) * x_is * w_is
        w_f, w_fs = quant_fp8(weight)
        x_f, x_fs = quant_fp8(x)
        out_f = scaled_mm_fp8(x_f, w_f, x_fs, w_fs)
        zero_i = round((x_i == 0).float().mean().item(), 4)
        zero_f = round((x_f == 0).float().mean().item(), 4)
        print(f"{name} int8 误差 {rel(out_i, ref)}  量化成 0 的激活占比 {zero_i}")
        print(f"{name} fp8  误差 {rel(out_f, ref)}  量化成 0 的激活占比 {zero_f}")


if __name__ == "__main__":
    hand_example()
    layer_example()
    outlier_example()
