"""reduce-scatter + all-gather = all-reduce，以及「分块 GEMM + 逐块发送」的重叠顺序。

对应文章《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》第九章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python rs_ag_overlap.py（无参数；固定了种子，重跑输出不变）

多张「卡」用张量列表模拟：ranks[i] 是第 i 张卡手里的张量。这里只验证数值和
各块的先后顺序，不涉及真实的跨卡通信，也不测时间。
每一段的打印语句和文章里对应代码块的调用代码逐字相同。
"""

import torch
import torch.nn.functional as F


# ---------- 第九章第 2 节：reduce-scatter、all-gather 与 all-reduce ----------
def all_reduce(ranks):
    total = torch.zeros_like(ranks[0])
    for t in ranks:
        total = total + t
    return [total.clone() for _ in ranks]

def reduce_scatter(ranks):
    """沿第 0 维切成 n 段，rank r 只拿到第 r 段的和。"""
    n = len(ranks)
    return [sum(t.chunk(n, dim=0)[r] for t in ranks) for r in range(n)]

def all_gather(shards):
    """每个 rank 拿到所有 rank 的段按 rank 顺序拼起来的结果。"""
    full = torch.cat(shards, dim=0)
    return [full.clone() for _ in shards]


# ---------- 第九章第 4 节：分块 GEMM + 逐块发送 ----------
def matmul_reduce_scatter_pipelined(xs, Ws, log):
    """行并行 GEMM 后接 reduce-scatter，按「先算发给别人的块，最后算自己的」排。

    xs[r]：rank r 手里的输入段 [T, K/n]；Ws[r]：rank r 的权重列 [N, K/n]。
    返回每个 rank 的输出 [T/n, N]：它负责的那段 token 的完整结果。
    """
    n = len(xs)
    out = [None] * n
    inbox = [[] for _ in range(n)]                 # inbox[dst]：dst 收到的部分和
    for step in range(1, n + 1):
        for r in range(n):
            dst = (r + step) % n                   # step = n 时 dst = r，自己那块最后算
            rows = xs[r].chunk(n, dim=0)[dst]      # 只算 dst 负责的那几行 token
            part = F.linear(rows, Ws[r])
            where = "留在本卡" if dst == r else f"发给 rank {dst}"
            log.append(f"step {step}: rank {r} 算第 {dst} 块，{where}")
            inbox[dst].append(part)
    for r in range(n):
        out[r] = sum(inbox[r])
    return out

def all_gather_matmul_pipelined(shards, W_cols, log):
    """序列并行的 all-gather 后接列并行 GEMM：先乘自己的段，再乘陆续收到的段。

    shards[r]：rank r 负责的那段 token 的激活 [T/n, K]；W_cols[r]：rank r 的权重行 [N/n, K]。
    返回每个 rank 的输出 [T, N/n]：所有 token、自己那几列输出。
    """
    n = len(shards)
    out = []
    for r in range(n):
        pieces = [None] * n
        for step in range(n):
            src = (r + step) % n                   # step 0 是自己的段，不用等通信
            pieces[src] = F.linear(shards[src], W_cols[r])
            log.append(f"rank {r} step {step}: 乘 rank {src} 的段")
        out.append(torch.cat(pieces, dim=0))
    return out


def main():
    torch.manual_seed(0)

    print("== 第九章第 2 节：两张卡、四个数 ==")
    ranks = [torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([10.0, 20.0, 30.0, 40.0])]
    rs = reduce_scatter(ranks)
    ag = all_gather(rs)
    print([t.tolist() for t in rs])
    print([t.tolist() for t in ag])
    print(all(torch.equal(a, b) for a, b in zip(ag, all_reduce(ranks))))

    print("== 第九章第 2 节：4 张卡、随机 [8, 6] ==")
    ranks = [torch.randn(8, 6) for _ in range(4)]
    ag = all_gather(reduce_scatter(ranks))
    ar = all_reduce(ranks)
    print(max(float((a - b).abs().max()) for a, b in zip(ag, ar)))

    print("== 第九章第 4 节：分块 GEMM + reduce-scatter ==")
    n, T, K, N = 2, 4, 4, 2
    x = torch.randn(T, K)
    W = torch.randn(N, K)
    xs, Ws = x.chunk(n, dim=-1), W.chunk(n, dim=-1)
    log = []
    out = matmul_reduce_scatter_pipelined(xs, Ws, log)
    print("\n".join(log))
    ref = F.linear(x, W).chunk(n, dim=0)
    print([round(float((o - r).abs().max()), 7) for o, r in zip(out, ref)])

    print("== 第九章第 4 节：all-gather + 分块 GEMM ==")
    W2 = torch.randn(N * n, K)
    shards = x.chunk(n, dim=0)
    log = []
    out = all_gather_matmul_pipelined(shards, W2.chunk(n, dim=0), log)
    print("\n".join(log))
    ref = F.linear(x, W2).chunk(n, dim=-1)
    print([round(float((o - r).abs().max()), 7) for o, r in zip(out, ref)])


if __name__ == "__main__":
    main()
