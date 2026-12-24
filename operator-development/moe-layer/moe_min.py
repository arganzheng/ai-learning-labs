"""MoE 层的最小实现：朴素版（逐专家掩码）与排序版（permute → 分段矩阵乘 → unpermute）。

对应文章《算子开发（07）：MoE 层（上）》第二、三章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python moe_min.py（无参数；随机输入一段固定了种子，重跑输出不变）

输出三段：
1. 手算例子（R0 的 3 个 token + R1–R4 各 1 个，共 7 个；4 个专家、top-2、hidden=2）的路由结果、排序索引和两种实现的输出；
2. 按 vLLM moe_align_block_size 的规则补齐到 BLOCK_SIZE_M 之后的 sorted_token_ids / expert_ids；
3. 随机输入（带门控 SiLU）下两种实现的最大差。
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- 路由
def route(router_logits, top_k):
    """softmax → top-k → 归一化。返回 (topk_weights, topk_ids)，形状都是 (M, top_k)。"""
    probs = torch.softmax(router_logits.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids


# ---------------------------------------------------------------- 一个专家的 FFN
def expert_ffn(x, w1, w2, gated):
    """x: (m, K)；w1: (2N, K)（门控）或 (N, K)（不门控）；w2: (K, N)。返回 (m, K)。"""
    h = x @ w1.T
    if gated:
        gate, up = h.chunk(2, dim=-1)  # 前 N 列是 gate，后 N 列是 up
        h = F.silu(gate) * up
    else:
        h = torch.relu(h)
    return h @ w2.T


# ---------------------------------------------------------------- 朴素版
def moe_naive(x, w1, w2, topk_weights, topk_ids, gated):
    M, K = x.shape
    E = w1.shape[0]
    top_k = topk_ids.shape[1]
    # 第 r 行是 token r // top_k 的一份拷贝，r = t * top_k + s
    x_rep = x.repeat_interleave(top_k, dim=0)
    flat_ids = topk_ids.reshape(-1)
    out = torch.zeros(M * top_k, w2.shape[1], dtype=x.dtype)
    for e in range(E):
        mask = flat_ids == e
        if mask.any():
            out[mask] = expert_ffn(x_rep[mask], w1[e], w2[e], gated)
    # 按 (token, slot) 排好的 (M, top_k, K) 乘权重再对 slot 求和
    return (out.view(M, top_k, -1) * topk_weights.unsqueeze(-1).to(x.dtype)).sum(dim=1)


# ---------------------------------------------------------------- 排序版
def permute(x, topk_ids, num_experts):
    """把 (token, slot) 对按专家排序。

    返回：
      x_perm  (M*top_k, K)   按专家排好的输入行
      order   (M*top_k,)     order[p] = 排序后第 p 行对应的展平下标 r
      offsets (E+1,)         专家 e 的行是 x_perm[offsets[e]:offsets[e+1]]
      inv     (M*top_k,)     inv[r] = 展平下标 r 排序后所在的行 p
    """
    top_k = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=num_experts)
    offsets = torch.zeros(num_experts + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(counts, dim=0)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel())
    x_perm = x[order // top_k]
    return x_perm, order, offsets, inv


def grouped_ffn(x_perm, offsets, w1, w2, gated):
    """每个专家对自己那一段连续的行做 FFN。GPU 上这个循环在一个 kernel 里完成。"""
    out = torch.empty(x_perm.shape[0], w2.shape[1], dtype=x_perm.dtype)
    bounds = offsets.tolist()
    for e in range(w1.shape[0]):
        lo, hi = bounds[e], bounds[e + 1]
        if hi > lo:
            out[lo:hi] = expert_ffn(x_perm[lo:hi], w1[e], w2[e], gated)
    return out


def unpermute_and_reduce(y_perm, inv, topk_weights):
    M, top_k = topk_weights.shape
    y = y_perm[inv]  # 回到 r = t * top_k + s 的顺序
    return (y.view(M, top_k, -1) * topk_weights.unsqueeze(-1).to(y.dtype)).sum(dim=1)


def moe_sorted(x, w1, w2, topk_weights, topk_ids, gated):
    x_perm, order, offsets, inv = permute(x, topk_ids, w1.shape[0])
    y_perm = grouped_ffn(x_perm, offsets, w1, w2, gated)
    return unpermute_and_reduce(y_perm, inv, topk_weights)


# ---------------------------------------------------------------- vLLM 的补齐布局
def align_block_size(topk_ids, block_size, num_experts):
    """复现 vLLM moe_align_block_size 的输出布局（纯 Python，便于对照）。

    每个专家的行数向上补齐到 block_size 的整数倍，补的位置填 topk_ids.numel()；
    expert_ids 每个块一项，记这个块属于哪个专家。
    """
    flat_ids = topk_ids.reshape(-1).tolist()
    pad = len(flat_ids)
    sorted_token_ids, expert_ids = [], []
    for e in range(num_experts):
        rows = [r for r, eid in enumerate(flat_ids) if eid == e]
        num_blocks = (len(rows) + block_size - 1) // block_size
        rows = rows + [pad] * (num_blocks * block_size - len(rows))
        sorted_token_ids += rows
        expert_ids += [e] * num_blocks
    return sorted_token_ids, expert_ids, len(sorted_token_ids)


# ---------------------------------------------------------------- 手算例子
def toy():
    """7 个 token：t0–t2 是 R0 的（prefill），t3–t6 是 R1–R4 的（decode，各 1 个）。"""
    x = torch.tensor([[1.0, 2.0], [2.0, 0.0], [1.0, 3.0],
                      [-1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [1.0, 1.0]])
    # 路由打分取成整数的自然对数，softmax 之后正好是这些整数除以行和
    router_logits = torch.log(
        torch.tensor(
            [
                [6.0, 2.0, 1.0, 1.0],
                [1.0, 1.0, 2.0, 6.0],
                [3.0, 1.0, 5.0, 1.0],
                [5.0, 1.0, 1.0, 3.0],
                [1.0, 6.0, 2.0, 1.0],
                [5.0, 1.0, 3.0, 1.0],
                [6.0, 1.0, 1.0, 2.0],
            ]
        )
    )
    w1 = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, -1.0], [0.0, 2.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            [[-1.0, 0.0], [1.0, 1.0]],
        ]
    )
    w2 = torch.tensor(
        [
            [[1.0, 1.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 1.0]],
            [[1.0, -1.0], [0.0, 2.0]],
        ]
    )
    return x, router_logits, w1, w2


def main():
    torch.set_printoptions(precision=4, sci_mode=False)

    print("== 1. 手算例子 ==")
    x, router_logits, w1, w2 = toy()
    topk_weights, topk_ids = route(router_logits, top_k=2)
    print("topk_ids     =", topk_ids.tolist())
    print("topk_weights =", [[round(v, 4) for v in row] for row in topk_weights.tolist()])

    x_perm, order, offsets, inv = permute(x, topk_ids, num_experts=4)
    print("order   (排序后第 p 行 ← 展平下标 r) =", order.tolist())
    print("offsets (专家 e 的行区间)           =", offsets.tolist())
    print("inv     (展平下标 r → 排序后的行 p) =", inv.tolist())

    y_naive = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=False)
    y_sorted = moe_sorted(x, w1, w2, topk_weights, topk_ids, gated=False)
    x_rep = x.repeat_interleave(2, dim=0)
    print("14 次专家 FFN（r、token、专家、输出）：")
    for k, e in enumerate(topk_ids.reshape(-1).tolist()):
        ffn = expert_ffn(x_rep[k : k + 1], w1[e], w2[e], gated=False)[0].tolist()
        print("  r=%2d  t%d  e%d  %s" % (k, k // 2, e, ffn))
    fmt = lambda y: [[round(v, 4) for v in row] for row in y.tolist()]
    print("朴素版输出 =", fmt(y_naive))
    print("排序版输出 =", fmt(y_sorted))
    print("最大差     =", (y_naive - y_sorted).abs().max().item())

    print("== 2. 补齐到 BLOCK_SIZE_M = 4 ==")
    sorted_token_ids, expert_ids, num_post_padded = align_block_size(
        topk_ids, block_size=4, num_experts=4
    )
    print("sorted_token_ids       =", sorted_token_ids)
    print("expert_ids             =", expert_ids)
    print("num_tokens_post_padded =", num_post_padded)

    print("== 3. 随机输入，门控 SiLU ==")
    torch.manual_seed(0)
    M, E, top_k, K, N = 64, 8, 2, 32, 48
    x = torch.randn(M, K)
    w1 = torch.randn(E, 2 * N, K) / K**0.5
    w2 = torch.randn(E, K, N) / N**0.5
    topk_weights, topk_ids = route(torch.randn(M, E), top_k)
    y_naive = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=True)
    y_sorted = moe_sorted(x, w1, w2, topk_weights, topk_ids, gated=True)
    counts = torch.bincount(topk_ids.reshape(-1), minlength=E)
    print("每个专家分到的行数 =", counts.tolist())
    print("最大差             =", (y_naive - y_sorted).abs().max().item())
    torch.testing.assert_close(y_naive, y_sorted, rtol=1e-5, atol=1e-5)
    print("assert_close 通过")


if __name__ == "__main__":
    main()
