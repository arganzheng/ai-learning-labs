"""用多个进程和一块共享内存写张量并行的 all-reduce。

对应文章《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》第二、三、五章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python shm_all_reduce.py（约十几秒；T = 8192 那一次要约 500 MB 内存）

一个进程当一张卡。共享内存当「别的卡也能读到的显存」：每个 rank 把自己的数据放进
自己那一格，到齐之后互相读、各自相加。GPU 上的 custom all-reduce 也是这个结构，
只是等待写在 kernel 里。这里只验证数值和先后顺序，不说明快慢。

标志位用普通的读写加轮询，x86 上够用；弱内存序的 CPU（ARM）要换成带内存屏障的原子操作。
"""

import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

X = torch.tensor([[1, 2], [2, 0], [0, 1], [1, 1], [3, 1], [2, 2], [1, 3]], dtype=torch.float32)
W = torch.tensor([[1, 10], [2, 30]], dtype=torch.float32)   # [输出维, 输入维]


def partial_sum(rank, world_size):
    """行并行线性层：rank 只拿到输入的一段和权重里对应的那几列。"""
    return F.linear(X.chunk(world_size, dim=-1)[rank], W.chunk(world_size, dim=-1)[rank])


class SharedMemory:
    """启动时分配一次，所有进程都能读写。"""
    def __init__(self, world_size, max_numel, dtype=torch.float32):
        self.buf = torch.zeros(world_size, max_numel, dtype=dtype).share_memory_()   # 每个 rank 的输入
        self.tmp = torch.zeros(world_size, max_numel, dtype=dtype).share_memory_()   # 两阶段的中间结果
        self.flag = torch.zeros(3, world_size, dtype=torch.int64).share_memory_()    # 每处等待一行


class ShmAllReduce:
    def __init__(self, rank, world_size, mem):
        self.rank, self.world_size, self.mem, self.seq = rank, world_size, mem, 0

    def wait_all(self, k):
        self.mem.flag[k, self.rank] = self.seq              # 我到了
        while (self.mem.flag[k] < self.seq).any():          # 等所有人都到
            time.sleep(0)

    def one_shot(self, x, slow_reader=0.0, wait_end=True):
        n, buf = x.numel(), self.mem.buf
        self.seq += 1
        buf[self.rank, :n] = x.reshape(-1)                  # ① 放进自己那一格
        self.wait_all(0)                                    # ② 等所有人都放好
        time.sleep(slow_reader)
        out = buf[0, :n].clone()                            # ③ 每个人把所有格子读一遍
        for r in range(1, self.world_size):
            out += buf[r, :n]
        if wait_end:
            self.wait_all(1)                                # ④ 等所有人都读完，格子才能再写
        return out.reshape(x.shape)

    def two_shot(self, x):
        n, buf, tmp = x.numel(), self.mem.buf, self.mem.tmp
        cut = [n * r // self.world_size for r in range(self.world_size + 1)]
        self.seq += 1
        buf[self.rank, :n] = x.reshape(-1)
        self.wait_all(0)
        lo, hi = cut[self.rank], cut[self.rank + 1]
        part = buf[0, lo:hi].clone()                        # ③ 只加自己负责的那一段
        for r in range(1, self.world_size):
            part += buf[r, lo:hi]
        tmp[self.rank, lo:hi] = part
        self.wait_all(1)                                    # 等每一段都加好
        out = torch.cat([tmp[r, cut[r]:cut[r + 1]] for r in range(self.world_size)])   # ④ 去各家取一段
        self.wait_all(2)                                    # 等所有人都取完
        return out.reshape(x.shape)


class Communicator:
    """每次调用按顺序问：这个输入你接不接。"""
    ONE_SHOT_MAX = 512 * 1024
    TWO_SHOT_MAX = 32 * 1024 * 1024

    def __init__(self, rank, world_size, mem):
        self.shm = ShmAllReduce(rank, world_size, mem)
        self.last = None

    def all_reduce(self, x):
        nbytes = x.numel() * x.element_size()
        if x.dtype == self.shm.mem.buf.dtype:
            if nbytes < self.ONE_SHOT_MAX:
                self.last = "one_shot"
                return self.shm.one_shot(x)
            if nbytes <= self.TWO_SHOT_MAX:
                self.last = "two_shot"
                return self.shm.two_shot(x)
        self.last = "gloo"                                  # 什么都接的兜底
        out = x.float()
        dist.all_reduce(out)
        return out.to(x.dtype)


def worker(rank, world_size, small, big, init_file):
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=world_size)
    torch.set_num_threads(1)

    def say(*args):                                         # 轮流打印，输出顺序固定
        for r in range(world_size):
            dist.barrier()
            if r == rank:
                print(*args, flush=True)
        dist.barrier()

    ar = ShmAllReduce(rank, world_size, small)
    part = partial_sum(rank, world_size)
    if rank == 0:
        print("== 第三章：手算例子 ==", flush=True)
    say(f"rank {rank} 部分和", part.int().tolist())
    a, b = ar.one_shot(part), ar.two_shot(part)
    say(f"rank {rank} 一阶段", a.int().tolist(), "与两阶段相同", torch.equal(a, b),
        "与不切分相同", torch.equal(a, F.linear(X, W)))

    if rank == 0:
        print("== 第三章：去掉最后那次等待 ==", flush=True)
    dist.barrier()
    first = ar.one_shot(part, slow_reader=0.5 * rank, wait_end=False)
    if rank == 0:
        small.buf[0, :part.numel()] = 100.0                 # rank 0 不等，直接放下一次的数据
    say(f"rank {rank} 第一次的结果", first.int().tolist())

    if rank == 0:
        print("== 第五章：按消息大小选 ==", flush=True)
    comm = Communicator(rank, world_size, big)
    for T in (7, 1000, 2048, 8192):
        gen = [torch.Generator().manual_seed(r) for r in range(world_size)]
        ranks = [torch.randn(T, 4096, generator=g).to(torch.bfloat16) for g in gen]
        out = comm.all_reduce(ranks[rank])
        ok = torch.equal(out, sum(ranks[1:], ranks[0]))
        if rank == 0:
            print(T, ranks[0].numel() * 2, comm.last, ok, flush=True)
        del ranks, out
    dist.destroy_process_group()


def main():
    print("== 第二章：不切分的结果 ==")
    print(F.linear(X, W).int().tolist(), flush=True)
    small = SharedMemory(2, 64)
    big = SharedMemory(2, Communicator.TWO_SHOT_MAX // 2, torch.bfloat16)
    init_file = os.path.join(tempfile.mkdtemp(), "init")
    mp.spawn(worker, args=(2, small, big, init_file), nprocs=2)

    print("== 第五章：四张卡时加法顺序不同，bf16 结果可能不同 ==")
    a, b, c, d = (torch.tensor(v, dtype=torch.bfloat16) for v in (256, 0, 1, 1))
    print("逐个加", ((a + b) + c + d).item(), "两两加", ((a + b) + (c + d)).item(),
          "先转 fp32 再加", (a.float() + b.float() + c.float() + d.float()).to(torch.bfloat16).item())


if __name__ == "__main__":
    main()
