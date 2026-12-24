"""all-reduce 拆成 reduce-scatter 和 all-gather，以及「算完一块就发一块」的顺序。

对应文章《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》第八、九章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python rs_ag_overlap.py

多张卡用列表模拟：ranks[i] 是第 i 张卡手里的张量。这里验证的是数值和各块的先后顺序，
没有跨卡通信，也不说明快慢。真正的两件事同时做，要在 GPU 上用两条 stream。
"""

import torch
import torch.nn.functional as F

from shm_all_reduce import W, X, partial_sum

W2 = torch.tensor([[1, 0], [1, 1]], dtype=torch.float32)          # 下一个列并行层，每张卡一行


def pad_tokens(x, n):
    """token 数补到卡数的整数倍，补的行填 0。"""
    return F.pad(x, (0, 0, 0, -x.shape[0] % n))


def reduce_scatter(ranks):
    n = len(ranks)
    padded = [pad_tokens(t, n) for t in ranks]
    return [sum(t.chunk(n)[r] for t in padded) for r in range(n)]  # rank r 只拿第 r 段的和


def all_gather(shards, num_tokens):
    full = torch.cat(shards)[:num_tokens]                          # 拼起来，去掉补的行
    return [full.clone() for _ in shards]


def matmul_reduce_scatter(xs, Ws, log):
    """行并行 GEMM + reduce-scatter：按收件人分块算，算完一块发一块。"""
    n = len(xs)
    xs = [pad_tokens(x, n) for x in xs]
    inbox = [[] for _ in range(n)]
    for step in range(1, n + 1):
        for r in range(n):
            dst = (r + step) % n                                   # 最后一步轮到自己
            part = F.linear(xs[r].chunk(n)[dst], Ws[r])            # 只算 dst 要的那几行
            inbox[dst].append(part)
            log.append(f"第 {step} 步 rank {r} 算第 {dst} 段，" + ("留下" if dst == r else f"发给 rank {dst}"))
    return [sum(parts) for parts in inbox]


def all_gather_matmul(shards, W_rows, log):
    """all-gather + 列并行 GEMM：先乘自己那段，再来一段乘一段。"""
    n = len(shards)
    out = []
    for r in range(n):
        pieces = [None] * n
        for step in range(n):
            src = (r + step) % n                                   # 第 0 步是自己的，不用等
            pieces[src] = F.linear(shards[src], W_rows[r])
            log.append(f"rank {r} 第 {step} 步乘 rank {src} 的段")
        out.append(torch.cat(pieces))
    return out


def main():
    n, T = 2, X.shape[0]
    ref = F.linear(X, W)
    ranks = [partial_sum(r, n) for r in range(n)]

    print("== 第八章：reduce-scatter 与 all-gather ==")
    shards = reduce_scatter(ranks)
    for r, s in enumerate(shards):
        print(f"rank {r}", s.int().tolist())
    print(all(torch.equal(t, ref) for t in all_gather(shards, T)))

    print("== 第九章：分块 GEMM + reduce-scatter ==")
    log = []
    out = matmul_reduce_scatter(X.chunk(n, dim=-1), W.chunk(n, dim=-1), log)
    print("\n".join(log))
    print([torch.equal(a, b) for a, b in zip(out, shards)])

    print("== 第九章：all-gather + 分块 GEMM ==")
    log = []
    cols = all_gather_matmul(shards, W2.chunk(n), log)
    print("\n".join(log))
    print([c[:T].reshape(-1).int().tolist() for c in cols])
    print(torch.equal(torch.cat(cols, dim=-1)[:T], F.linear(ref, W2)))

    print("== 附加：4 张卡、随机的 [30, 8] ==")
    torch.manual_seed(0)
    x, w = torch.randn(30, 8), torch.randn(6, 8)
    out = matmul_reduce_scatter(x.chunk(4, dim=-1), w.chunk(4, dim=-1), [])
    print("最大差 %.1e" % (torch.cat(out)[:30] - F.linear(x, w)).abs().max())


if __name__ == "__main__":
    main()
