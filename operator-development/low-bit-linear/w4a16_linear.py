"""W4A16 线性层的最小实现：4 bit 权重打包进 int32，前向时解包、乘 scale、做矩阵乘。

依赖：只要 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU 和其他包。
运行：python w4a16_linear.py（几秒钟；随机种子固定为 0，重跑输出不变）
输出：先是第二章八个权重的手算例子，再是第三章 K=256、N=64 那一层的形状、字节数和误差。

对应文章：《算子开发（03）：低比特线性层》第二、三章。
"""

import torch
import torch.nn.functional as F

BITS = 4
PACK = 32 // BITS  # 一个 int32 装 8 个 4 bit 数
BIAS = 8  # uint4b8：存的是 q + 8
MASK = (1 << BITS) - 1


def quantize_sym(w: torch.Tensor, group_size: int):
    """对称量化。w 的形状是 [K, N]（输入维在前），沿 K 每 group_size 个一组。

    返回 u（[K, N]，取值 0..15 的存储值）和 scale（[K // group_size, N]）。
    """
    K, N = w.shape
    g = w.reshape(K // group_size, group_size, N)
    # 每组一个 scale：让组内最大值落在 7、最小值落在 -8 以内
    scale = torch.maximum(g.amax(dim=1) / 7, -g.amin(dim=1) / 8)  # [K // G, N]
    q = torch.round(g / scale[:, None, :]).clamp(-8, 7)
    u = (q + BIAS).to(torch.int32).reshape(K, N)
    return u, scale


def pack_along_k(u: torch.Tensor) -> torch.Tensor:
    """布局 A（GPTQ checkpoint 的布局）：沿输入维 K 每 8 个打包，[K, N] -> [K // 8, N]。"""
    K, N = u.shape
    out = torch.zeros(K // PACK, N, dtype=torch.int32)
    for i in range(PACK):
        out |= u[i::PACK, :] << (BITS * i)
    return out


def unpack_along_k(p: torch.Tensor) -> torch.Tensor:
    Kp, N = p.shape
    out = torch.zeros(Kp * PACK, N, dtype=torch.int32)
    for i in range(PACK):
        out[i::PACK, :] = (p >> (BITS * i)) & MASK
    return out


def pack_along_n(u: torch.Tensor) -> torch.Tensor:
    """布局 B：沿输出维 N 每 8 个打包，[K, N] -> [K, N // 8]。"""
    K, N = u.shape
    out = torch.zeros(K, N // PACK, dtype=torch.int32)
    for i in range(PACK):
        out |= u[:, i::PACK] << (BITS * i)
    return out


def unpack_along_n(p: torch.Tensor) -> torch.Tensor:
    K, Np = p.shape
    out = torch.zeros(K, Np * PACK, dtype=torch.int32)
    for i in range(PACK):
        out[:, i::PACK] = (p >> (BITS * i)) & MASK
    return out


def w4a16_linear(x, packed, scale, group_size, unpack):
    """前向：解包 -> 减偏置 -> 乘 scale -> 矩阵乘。x 是 [M, K]，返回 [M, N]。"""
    u = unpack(packed)  # [K, N]，0..15
    q = (u - BIAS).to(x.dtype)  # -8..7
    w_hat = q * scale.repeat_interleave(group_size, dim=0)  # [K, N]
    return x @ w_hat


def hand_example():
    print("== 手算例子：8 个权重，一组 ==")
    w = torch.tensor([0.13, -0.40, 0.33, 0.05, -0.21, 0.56, -0.07, 0.30]).reshape(8, 1)
    u, scale = quantize_sym(w, group_size=8)
    q = u - BIAS
    w_hat = q * scale.item()
    packed = pack_along_k(u)
    print("scale       =", round(scale.item(), 4))
    print("q           =", q.flatten().tolist())
    print("u = q + 8   =", u.flatten().tolist())
    print("w_hat       =", [round(v, 2) for v in w_hat.flatten().tolist()])
    print("w_hat - w   =", [round(v, 2) for v in (w_hat - w).flatten().tolist()])
    print("packed      =", packed.item(), "=", hex(packed.item() & 0xFFFFFFFF))
    x = torch.tensor([[1.0, 2.0, -1.0, 0.5, 2.0, 1.0, -2.0, 1.0]])
    print("x @ w       =", round((x @ w).item(), 4))
    print("x @ w_hat   =", round(w4a16_linear(x, packed, scale, 8, unpack_along_k).item(), 4))


def layer_example():
    print("== 一个 K=256, N=64 的层，group_size=32 ==")
    torch.manual_seed(0)
    M, K, N, G = 4, 256, 64, 32
    weight = torch.randn(N, K) * 0.05  # nn.Linear 的布局 [out, in]
    x = torch.randn(M, K)
    ref = F.linear(x, weight)  # 未量化的参考

    w_kn = weight.t().contiguous()  # [K, N]
    u, scale = quantize_sym(w_kn, G)

    packed_a = pack_along_k(u)  # [K // 8, N]

    out_a = w4a16_linear(x, packed_a, scale, G, unpack_along_k)
    rel = (out_a - ref).abs().mean() / ref.abs().mean()
    print("float32 权重字节 :", weight.numel() * 4)
    print("布局 A 形状/字节 :", tuple(packed_a.shape), packed_a.numel() * 4)
    print("scale 形状/字节  :", tuple(scale.shape), scale.numel() * 4)
    print("与 F.linear 的平均相对误差:", round(rel.item(), 4))

    packed_b = pack_along_n(u)  # [K, N // 8]
    out_b = w4a16_linear(x, packed_b, scale, G, unpack_along_n)
    print("布局 B 形状/字节 :", tuple(packed_b.shape), packed_b.numel() * 4)
    print("A 与 B 输出逐位相同   :", torch.equal(out_a, out_b))

    # 用错解包方式：把布局 B 的字节当成布局 A 来读
    wrong = unpack_along_k(packed_b.reshape(K // PACK, N))
    q = (wrong - BIAS).to(x.dtype)
    out_wrong = x @ (q * scale.repeat_interleave(G, dim=0))
    rel_wrong = (out_wrong - ref).abs().mean() / ref.abs().mean()
    print("布局读错时的平均相对误差  :", round(rel_wrong.item(), 4))


if __name__ == "__main__":
    hand_example()
    layer_example()
