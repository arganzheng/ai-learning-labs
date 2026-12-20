"""最小的 W4A16 GEMM Triton kernel：权重保持 int32 打包，在 K 循环里边读边解包。

权重布局与 w4a16_linear.py 的 pack_along_k 相同（《低比特线性层》第三章的布局 A，也是 GPTQ
checkpoint 的 qweight）：qweight 是 [K // 8, N] 的 int32，第 k 行、第 n 列的 4 bit 存储值在
qweight[k // 8, n] 的第 4 * (k % 8) 到 4 * (k % 8) + 3 位；存的是 q + 8（uint4b8），没有单独的
zero point。scale 是 [K // group_size, N]。

每个 program 算输出的一个 [BLOCK_M, BLOCK_N] 块。K 循环每轮：
  读 x 的 [BLOCK_M, BLOCK_K] 块；
  按行号 k // 8 读 qweight 里覆盖这 BLOCK_K 行的 int32，移位、掩码解出 u，减 8 得 q；
  乘本组那一行 scale，得到 fp16 的 [BLOCK_K, BLOCK_N] 权重块（只在寄存器里）；
  tl.dot 累加到 fp32。
约束：K % group_size == 0（格式本身）；group_size % BLOCK_K == 0（一个 K 块只落在一组里）。

依赖：torch、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_w4a16.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_w4a16.py
               （解释器在 CPU 上逐个 program 执行，慢，所以默认尺寸很小，几秒内跑完）
对拍：同目录 w4a16_linear.py 的 quantize_sym、pack_along_k、unpack_along_k、w4a16_linear
（第三章第 1、2 节）。只对拍，不计时。
"""

import torch
import triton
import triton.language as tl

from w4a16_linear import pack_along_k, quantize_sym, unpack_along_k, w4a16_linear

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def w4a16_gemm_kernel(x_ptr, qw_ptr, s_ptr, y_ptr, M, N, K,
                      stride_xm, stride_qk, stride_sk, stride_ym,
                      GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)                     # 第几个 M 块
    pid_n = tl.program_id(1)                     # 第几个 N 块
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M                          # decode 时 M 只有 1..4，其余行是补的
    n_mask = offs_n < N                          # 最后一个 N 块可能不满
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)                     # [BLOCK_M, BLOCK_K] fp16
        packed = tl.load(qw_ptr + (offs_k // 8)[:, None] * stride_qk + offs_n[None, :],
                         mask=n_mask[None, :], other=0)                  # [BLOCK_K, BLOCK_N] int32
        u = (packed >> ((offs_k % 8) * 4)[:, None]) & 0xF              # 第 k 行取第 k % 8 个 4 bit
        s = tl.load(s_ptr + (k0 // GROUP_SIZE) * stride_sk + offs_n,
                    mask=n_mask, other=0.0)                              # 本组的一行 scale [BLOCK_N]
        w = (u - 8).to(tl.float16) * s[None, :]                           # 减偏置、乘 scale
        acc += tl.dot(x, w)                                               # fp16 × fp16，fp32 累加
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def w4a16_triton(x, qweight, scales, group_size, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32):
    """x: [M, K] fp16；qweight: [K // 8, N] int32；scales: [K // group_size, N] fp16。"""
    M, K = x.shape
    N = qweight.shape[1]
    assert qweight.shape[0] * 8 == K and K % group_size == 0
    assert group_size % BLOCK_K == 0, "一个 K 块必须落在同一组里，才能只读一行 scale"
    assert x.is_contiguous() and qweight.is_contiguous() and scales.is_contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    w4a16_gemm_kernel[grid](x, qweight, scales, y, M, N, K,
                            x.stride(0), qweight.stride(0), scales.stride(0), y.stride(0),
                            GROUP_SIZE=group_size, BLOCK_M=BLOCK_M,
                            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return y


# ---------------------------------------------------------------------------
# 对拍
# ---------------------------------------------------------------------------
def check(name, M, K, N, G, BLOCK_K=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(K, N, generator=g) * 0.05          # [K, N]，输入维在前
    x = torch.randn(M, K, generator=g)
    u, scale = quantize_sym(w, G)                      # 第三章第 1 节
    qweight = pack_along_k(u)                          # [K // 8, N]，布局 A
    x16, s16 = x.half(), scale.half()
    # 参考：CPU 上整块解包成 w_hat 再相乘（第三章第 2 节），输入用同样舍入到 fp16 的 x、scale
    ref = w4a16_linear(x16.float(), qweight, s16.float(), G, unpack_along_k)
    y = w4a16_triton(x16.to(DEVICE), qweight.to(DEVICE), s16.to(DEVICE), G,
                     BLOCK_K=BLOCK_K).float().cpu()
    err = (y - ref).abs().max().item()
    ok = torch.allclose(y, ref, rtol=1e-2, atol=1e-2)
    print(f"{name}: M={M}、K={K}、N={N}、group_size={G}、BLOCK_K={BLOCK_K}，"
          f"K 方向 {K // G} 组，N 方向 {triton.cdiv(N, 32)} 块（最后一块 {N - (triton.cdiv(N, 32) - 1) * 32} 列）")
    print(f"  最大绝对误差 {err:.2e}，allclose(rtol=1e-2, atol=1e-2): {ok}")


if __name__ == "__main__":
    print(f"device = {DEVICE}")
    check("decode，M=1", M=1, K=256, N=72, G=32)
    check("decode，M=4，一组跨两个 K 块", M=4, K=256, N=72, G=64)
    check("M=3，K 块比一组小", M=3, K=128, N=40, G=128, BLOCK_K=16)
    check("M=20，跨两个 M 块", M=20, K=192, N=64, G=32)
