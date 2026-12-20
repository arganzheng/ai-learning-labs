"""最小的分组 LoRA kernel：lora_shrink + lora_expand 两个 Triton kernel，按排序后的行号表按组取行。

y += s·(xA)B，每一行按自己的槽位号取 A、B（槽位号 -1 = 不挂 LoRA，跳过）。
吃的是《LoRA》第三章 lora_grouped 算出的排序索引表：
  order  —— 按槽位稳定排序后的行号（x 不搬动，只排行号）；
  ids    —— 每组的槽位号（-1 也算一组）；
  starts —— 每组在 order 里的起点；
  counts —— 每组的行数。
grid 按 (M 块, N 块, 组) 开；shrink 的 N 只有 r 列、一块就装下，第二维拿来做 split-K。

依赖：torch、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_lora_shrink_expand.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_lora_shrink_expand.py
               （解释器在 CPU 上逐个 program 执行，慢，所以默认尺寸很小，几秒内跑完）
对拍：同目录 lora_min.py 里 float64 的 reference（第三章第 5 节）。只对拍，不计时。
"""

import torch
import triton
import triton.language as tl

from lora_min import reference, stack_adapters

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def lora_shrink_kernel(x_ptr, a_ptr, h_ptr, order_ptr, ids_ptr, starts_ptr, counts_ptr,
                       IN, R, stride_xm, stride_a0, stride_a1, stride_hm,
                       BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr,
                       BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_m = tl.program_id(0)                     # 组内第几个 M 块
    pid_k = tl.program_id(1)                     # 第几份 split-K
    g = tl.program_id(2)                         # 第几组
    slot = tl.load(ids_ptr + g)
    if slot < 0:                                 # 「不挂」这一组：什么都不做
        return
    n = tl.load(counts_ptr + g)
    if pid_m * BLOCK_M >= n:                     # 这一组没有这么多行
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < n                          # 组的最后一块可能不满
    rows = tl.load(order_ptr + tl.load(starts_ptr + g) + offs_m, mask=m_mask, other=0)
    offs_r = tl.arange(0, BLOCK_R)
    r_mask = offs_r < R
    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k in range(0, tl.cdiv(IN, BLOCK_K * SPLIT_K)):
        offs_k = (k * SPLIT_K + pid_k) * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < IN
        xt = tl.load(x_ptr + rows[:, None] * stride_xm + offs_k[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        at = tl.load(a_ptr + slot * stride_a0 + offs_r[None, :] * stride_a1 + offs_k[:, None],
                     mask=k_mask[:, None] & r_mask[None, :], other=0.0)
        acc += tl.dot(xt, at, input_precision="ieee")
    tl.atomic_add(h_ptr + rows[:, None] * stride_hm + offs_r[None, :], acc,
                  mask=m_mask[:, None] & r_mask[None, :])


@triton.jit
def lora_expand_kernel(h_ptr, b_ptr, y_ptr, order_ptr, ids_ptr, starts_ptr, counts_ptr,
                       OUT, R, stride_hm, stride_b0, stride_b1, stride_ym,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)                     # 输出列的第几块
    g = tl.program_id(2)
    slot = tl.load(ids_ptr + g)
    if slot < 0:
        return
    n = tl.load(counts_ptr + g)
    if pid_m * BLOCK_M >= n:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < n
    rows = tl.load(order_ptr + tl.load(starts_ptr + g) + offs_m, mask=m_mask, other=0)
    offs_r = tl.arange(0, BLOCK_R)
    r_mask = offs_r < R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < OUT
    ht = tl.load(h_ptr + rows[:, None] * stride_hm + offs_r[None, :],
                 mask=m_mask[:, None] & r_mask[None, :], other=0.0)
    bt = tl.load(b_ptr + slot * stride_b0 + offs_n[None, :] * stride_b1 + offs_r[:, None],
                 mask=r_mask[:, None] & n_mask[None, :], other=0.0)
    acc = tl.dot(ht.to(bt.dtype), bt, input_precision="ieee")
    y_ptrs = y_ptr + rows[:, None] * stride_ym + offs_n[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    y_old = tl.load(y_ptrs, mask=mask, other=0.0)
    tl.store(y_ptrs, (y_old.to(tl.float32) + acc).to(y_ptr.dtype.element_ty), mask=mask)


def lora_triton(x, base_out, A_stk, B_stk, token_lora,
                BLOCK_M=16, BLOCK_N=32, BLOCK_K=16, SPLIT_K=2):
    """x: [T, in]；A_stk: [max_loras, max_rank, in]；B_stk: [max_loras, out, max_rank]（已乘 s）。"""
    assert x.is_contiguous() and A_stk.is_contiguous() and B_stk.is_contiguous()
    T, IN = x.shape
    R, OUT = A_stk.shape[1], B_stk.shape[1]
    _, order = torch.sort(token_lora, stable=True)  # 与 lora_grouped 同一张表
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    h = torch.zeros(T, R, dtype=torch.float32, device=x.device)  # split-K 要原子加，先清零
    y = base_out.clone()
    BLOCK_R = max(16, triton.next_power_of_2(R))            # tl.dot 的 K 维至少 16
    G = ids.numel()
    grid = (triton.cdiv(T, BLOCK_M), SPLIT_K, G)
    lora_shrink_kernel[grid](x, A_stk, h, order, ids, starts, counts,
                             IN, R, x.stride(0), A_stk.stride(0), A_stk.stride(1), h.stride(0),
                             BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K, SPLIT_K=SPLIT_K)
    grid = (triton.cdiv(T, BLOCK_M), triton.cdiv(OUT, BLOCK_N), G)
    lora_expand_kernel[grid](h, B_stk, y, order, ids, starts, counts,
                             OUT, R, h.stride(0), B_stk.stride(0), B_stk.stride(1), y.stride(0),
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R)
    return y


# ---------------------------------------------------------------------------
# 对拍
# ---------------------------------------------------------------------------
def check(name, IN, OUT, ranks, max_rank, token_lora_list, seed):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(IN, OUT, generator=g) * 0.1
    adapters = []
    for r in ranks:
        A = torch.randn(IN, r, generator=g) * 0.1
        B = torch.randn(r, OUT, generator=g) * 0.1
        adapters.append((A, B, 16.0 / r))                  # alpha = 16
    A_stk, B_stk = stack_adapters(adapters, len(ranks), max_rank, IN, OUT)
    token_lora = torch.tensor(token_lora_list, dtype=torch.long)
    x = torch.randn(len(token_lora_list), IN, generator=g)
    ref = reference(x, W, adapters, token_lora)              # float64，逐行
    base = x @ W
    y = lora_triton(x.to(DEVICE), base.to(DEVICE), A_stk.to(DEVICE), B_stk.to(DEVICE),
                    token_lora.to(DEVICE)).cpu()
    err = (y.double() - ref).abs().max().item()
    ok = torch.allclose(y.double(), ref, rtol=1e-4, atol=1e-4)
    print(f"{name}: T={len(token_lora_list)}，in {IN}、out {OUT}，rank {ranks}（max {max_rank}）")
    print(f"  最大绝对误差 {err:.2e}，allclose(rtol=1e-4, atol=1e-4): {ok}")


if __name__ == "__main__":
    print(f"device = {DEVICE}")
    # 第 5 节「大一点的批」：15 个 token、4 个 adapter、一行不挂；15 不整除 BLOCK_M
    check("第三章的批", 64, 96, [8, 4, 8, 2], 8,
          [0, 0, 0, 0, 0, 2, -1, 0, 0, 0, 0, 1, 3, 3, 2], seed=0)
    # 槽位 0 有 21 行（第二个 M 块只有 5 行）；in、out 不整除块长；槽位 2 没出现
    mix = [0] * 12 + [-1, 1, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1]
    check("混入不挂的行", 40, 50, [4, 16, 8], 16, mix, seed=1)
    # 整批都不挂：每个 program 读到 -1 就返回，y 应等于基座输出
    check("整批不挂", 24, 32, [4], 4, [-1] * 5, seed=2)
