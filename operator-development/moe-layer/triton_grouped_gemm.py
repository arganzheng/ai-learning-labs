"""最小的分组矩阵乘 kernel：一次启动做完所有专家的矩阵乘，照 vLLM fused_moe_kernel 的骨架写。

吃的是 moe_min.py 里 align_block_size 算出的两个索引数组：
  sorted_token_ids —— 按专家排好、每个专家补齐到 BLOCK_M 整数倍的展平下标 r；
  expert_ids       —— 每个行块属于哪个专家。
grid 按 (行块, 输出列块) 开。一个 program 负责一个行块（同一个专家的 BLOCK_M 行）× 一段输出列。
输入不搬动：kernel 里按 r // top_k 取行；输出直接写到第 r 行，所以不需要还原。
一层调两次：第一次乘 w1（A 是原始输入，除数是 top_k），第二次乘 w2（A 是中间结果，除数是 1）。

依赖：torch、triton>=3.8。
运行：
  有 NVIDIA / AMD GPU：python triton_grouped_gemm.py
  没有 GPU：          TRITON_INTERPRET=1 python triton_grouped_gemm.py
                     （解释器在 CPU 上逐个 program 执行，默认尺寸很小，几秒内跑完）
对拍：同目录 moe_min.py 的 moe_naive。只对拍，不计时。
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from moe_min import align_block_size, moe_naive, route, toy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def grouped_gemm_kernel(a_ptr, w_ptr, c_ptr, sorted_token_ids_ptr, expert_ids_ptr,
                        num_valid, row_div, IN, OUT, stride_am, stride_w0, stride_w1, stride_cm,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)                          # 第几个行块
    pid_n = tl.program_id(1)                          # 输出列的第几段
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)  # 整个块只有一个专家
    r = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    row_mask = r < num_valid                          # 补位的下标是 M * top_k，挡掉
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < OUT
    a_rows = r // row_div                             # 展平下标 → 输入的第几行
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(IN, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < IN
        a = tl.load(a_ptr + a_rows[:, None] * stride_am + offs_k[None, :],
                    mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + e * stride_w0 + offs_n[None, :] * stride_w1 + offs_k[:, None],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, w, input_precision="ieee")
    tl.store(c_ptr + r[:, None] * stride_cm + offs_n[None, :], acc,
             mask=row_mask[:, None] & n_mask[None, :])


def grouped_gemm(a, w, num_rows, sorted_token_ids, expert_ids, row_div,
                 block_m, block_n=16, block_k=16):
    """a：(行数, IN)；w：(E, OUT, IN)。返回 (num_rows, OUT)，第 r 行对应展平下标 r。"""
    c = torch.empty(num_rows, w.shape[1], dtype=torch.float32, device=a.device)
    grid = (expert_ids.numel(), triton.cdiv(w.shape[1], block_n))
    grouped_gemm_kernel[grid](
        a, w, c, sorted_token_ids, expert_ids,
        num_rows, row_div, w.shape[2], w.shape[1],
        a.stride(0), w.stride(0), w.stride(1), c.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return c


def moe_triton(x, w1, w2, topk_weights, topk_ids, gated, block_m):
    M, top_k = topk_ids.shape
    ids, experts, _ = align_block_size(topk_ids, block_m, w1.shape[0])
    ids = torch.tensor(ids, dtype=torch.int32, device=x.device)
    experts = torch.tensor(experts, dtype=torch.int32, device=x.device)
    h = grouped_gemm(x, w1, M * top_k, ids, experts, top_k, block_m)
    if gated:
        gate, up = h.chunk(2, dim=-1)
        h = F.silu(gate) * up
    else:
        h = torch.relu(h)
    h = h.contiguous()
    y = grouped_gemm(h, w2, M * top_k, ids, experts, 1, block_m)
    return (y.view(M, top_k, -1) * topk_weights.unsqueeze(-1)).sum(dim=1)


def check(name, x, w1, w2, topk_weights, topk_ids, gated, block_m):
    ref = moe_naive(x, w1, w2, topk_weights, topk_ids, gated)
    args = [t.contiguous().to(DEVICE) for t in (x, w1, w2, topk_weights, topk_ids)]
    out = moe_triton(*args, gated, block_m).cpu()
    ids, experts, n = align_block_size(topk_ids, block_m, w1.shape[0])
    diff = (out - ref).abs().max().item()
    print("%s：BLOCK_M = %2d，%2d 个行块，%3d 个位置里补位 %2d 个，最大差 %.2e，allclose %s"
          % (name, block_m, len(experts), n, n - topk_ids.numel(), diff,
             torch.allclose(out, ref, rtol=1e-5, atol=1e-5)))
    return out


def main():
    print("设备", DEVICE)
    x, router_logits, w1, w2 = toy()
    weights, ids = route(router_logits, top_k=2)
    out = check("手算例子", x, w1, w2, weights, ids, False, 4)
    print("输出 =", [[round(v, 4) for v in row] for row in out.tolist()])

    torch.manual_seed(0)
    M, E, top_k, K, N = 30, 5, 2, 20, 24           # K、N 都不是块长的整数倍
    x = torch.randn(M, K)
    w1 = torch.randn(E, 2 * N, K) / K**0.5
    w2 = torch.randn(E, K, N) / N**0.5
    logits = torch.randn(M, E)
    logits[:, 3] = -20.0                           # 专家 3 一个 token 也分不到
    weights, ids = route(logits, top_k)
    print("每个专家分到的行数 =", torch.bincount(ids.reshape(-1), minlength=E).tolist())
    for block_m in (4, 16):
        check("随机输入", x, w1, w2, weights, ids, True, block_m)


if __name__ == "__main__":
    main()
