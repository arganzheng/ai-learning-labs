"""把 all-reduce 里「读所有卡的数据并相加」写成一个 Triton kernel。

对应文章《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》第三章。
kernel 收到的是两个普通指针：一个指向本卡显存，一个指向另一张卡的显存。
对 kernel 来说两者没有区别，读另一张卡时硬件自己走 NVLink 或 PCIe。

依赖：torch、triton>=3.8。
运行：
  没有 GPU：TRITON_INTERPRET=1 python triton_all_reduce.py（解释器在 CPU 上逐个 program 执行）
  有 GPU：  python triton_all_reduce.py（两个「卡」的缓冲区都放在同一张卡上，只验证数值）
真正跨卡时，另一张卡的指针来自 CUDA IPC：torch.multiprocessing 把一个 CUDA 张量传给另一个
进程，对方拿到的就是指向原卡显存的张量。到齐和读完的两次等待见 shm_all_reduce.py。
"""

import torch
import triton
import triton.language as tl

from shm_all_reduce import W, X, partial_sum

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def reduce_kernel(buf0_ptr, buf1_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr):
    offs = lo + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)   # 这个 program 负责的一小段
    mask = offs < hi
    a = tl.load(buf0_ptr + offs, mask=mask, other=0.0)           # rank 0 的显存
    b = tl.load(buf1_ptr + offs, mask=mask, other=0.0)           # rank 1 的显存
    tl.store(out_ptr + offs, a + b, mask=mask)                   # 写回本卡


def reduce_range(bufs, out, lo, hi, block=4):
    reduce_kernel[(triton.cdiv(hi - lo, block),)](bufs[0], bufs[1], out, lo, hi, BLOCK=block)


def one_shot(rank, bufs):
    out = torch.zeros_like(bufs[rank])
    reduce_range(bufs, out, 0, out.numel())                      # 整段都加
    return out


def two_shot(bufs):
    n, world_size = bufs[0].numel(), len(bufs)
    cut = [n * r // world_size for r in range(world_size + 1)]
    tmps = [torch.zeros_like(b) for b in bufs]
    for r in range(world_size):                                  # 第一阶段：每张卡只加自己那段
        reduce_range(bufs, tmps[r], cut[r], cut[r + 1])
    full = torch.cat([tmps[r][cut[r]:cut[r + 1]] for r in range(world_size)])   # 第二阶段：各取一段
    return [full.clone() for _ in bufs]


def main():
    print("设备", DEVICE)
    bufs = [partial_sum(r, 2).reshape(-1).contiguous().to(DEVICE) for r in range(2)]
    ref = (X @ W.T).reshape(-1)
    for r in range(2):
        out = one_shot(r, bufs).cpu()
        print(f"rank {r} 一阶段", out.view(7, 2).int().tolist(), torch.equal(out, ref))
    print("两阶段", all(torch.equal(o.cpu(), ref) for o in two_shot(bufs)))

    torch.manual_seed(0)
    big = [torch.randn(7 * 37, device=DEVICE) for _ in range(2)]  # 259 个数，不是 BLOCK 的整数倍
    ref = big[0] + big[1]
    print("随机输入", torch.equal(one_shot(0, big), ref), all(torch.equal(o, ref) for o in two_shot(big)))


if __name__ == "__main__":
    main()
