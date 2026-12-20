"""张量并行的 all-reduce：手算例子、朴素实现、按消息大小选实现的最小分发器。

对应文章《算子开发（06）：每步动态选择的算子——all-reduce 与采样》第二、三章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python allreduce_dispatch.py（无参数；固定了种子，重跑输出不变；
      T = 8192 那一次要几百 MB 内存）

两个「rank」用两个张量的列表模拟：ranks[i] 是第 i 张卡手里的张量。
每一段的打印语句和文章里对应代码块的调用代码逐字相同。
"""

import torch
import torch.nn.functional as F


# ---------- 第三章第 1 节：部分和与朴素 all-reduce ----------
def row_parallel_partials(x, W, tp_size):
    xs = x.chunk(tp_size, dim=-1)          # 每个 rank 手里的输入段
    Ws = W.chunk(tp_size, dim=-1)          # 每个 rank 手里的权重列
    return [F.linear(xs[r], Ws[r]) for r in range(tp_size)]


def naive_all_reduce(ranks):
    total = torch.zeros_like(ranks[0])
    for t in ranks:                        # 固定按 rank 0、1、... 的顺序加
        total = total + t
    return [total.clone() for _ in ranks]  # 每个 rank 各得一份


# ---------- 第三章第 2 节：两个假实现，各带一个 should_use ----------
class OneShotAllReduce:
    """小消息用：每个 rank 一趟读完所有 rank 的数据并相加。"""
    name = "one_shot"

    def __init__(self, world_size, max_size):
        self.disabled = world_size not in (2, 4, 8)
        self.max_size = max_size

    def should_use(self, ranks):
        x = ranks[0]
        if self.disabled:
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        return nbytes % 16 == 0 and nbytes < self.max_size

    def all_reduce(self, ranks):
        return naive_all_reduce(ranks)


class TwoShotAllReduce:
    """大消息用：先每个 rank 只对自己负责的一段求和，再把各段拼起来发给所有人。"""
    name = "two_shot"

    def __init__(self, world_size, max_size):
        self.disabled = False
        self.world_size = world_size
        self.max_size = max_size

    def should_use(self, ranks):
        x = ranks[0]
        return not self.disabled and x.numel() * x.element_size() <= self.max_size

    def all_reduce(self, ranks):
        n = self.world_size
        flat = [t.reshape(-1) for t in ranks]
        owned = [sum(f.chunk(n)[r] for f in flat) for r in range(n)]   # 第一趟
        full = torch.cat(owned).reshape(ranks[0].shape)                # 第二趟
        return [full.clone() for _ in ranks]


# ---------- 第三章第 3 节：分发器 ----------
class Communicator:
    def __init__(self, world_size):
        # 所有候选都在启动时建好
        self.one_shot = OneShotAllReduce(world_size, max_size=512 * 1024)
        self.two_shot = TwoShotAllReduce(world_size, max_size=32 * 1024 * 1024)
        self.last = None

    def all_reduce(self, ranks):
        if self.one_shot.should_use(ranks):
            self.last = self.one_shot.name
            return self.one_shot.all_reduce(ranks)
        if self.two_shot.should_use(ranks):
            self.last = self.two_shot.name
            return self.two_shot.all_reduce(ranks)
        self.last = "fallback"
        return naive_all_reduce(ranks)


def main():
    torch.manual_seed(0)

    print("== 第三章第 1 节：手算例子 ==")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    W = torch.tensor([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, 1.0, -1.0]])
    parts = row_parallel_partials(x, W, tp_size=2)
    print(F.linear(x, W).tolist(), parts[0].tolist(), parts[1].tolist())
    print(naive_all_reduce(parts)[0].tolist())

    print("== 第三章第 3 节：分发器 ==")
    comm = Communicator(world_size=2)
    for T in (1, 32, 64, 2048, 8192):
        ranks = [torch.randn(T, 4096).to(torch.bfloat16) for _ in range(2)]
        out = comm.all_reduce(ranks)
        nbytes = ranks[0].numel() * ranks[0].element_size()
        print(T, nbytes, comm.last, torch.equal(out[0], naive_all_reduce(ranks)[0]))

    print("== 附加 1：输入不满足条件时落到下一个 ==")
    ranks = [torch.ones(3, 5, dtype=torch.bfloat16) for _ in range(2)]  # 30 B，不是 16 的倍数
    comm.all_reduce(ranks)
    print("3x5 bf16 (30 B)  ->", comm.last)
    ranks = [torch.ones(4, 4, dtype=torch.int32) for _ in range(2)]     # 整数
    comm.all_reduce(ranks)
    print("4x4 int32 (64 B) ->", comm.last)

    print("== 附加 2：四个 rank 时加法顺序不同，bf16 结果可能差一个末位 ==")
    torch.manual_seed(1)
    ranks = [torch.randn(64, 4096).to(torch.bfloat16) for _ in range(4)]
    a = ((ranks[0] + ranks[1]) + ranks[2]) + ranks[3]
    b = (ranks[0] + ranks[1]) + (ranks[2] + ranks[3])
    diff = (a.float() - b.float()).abs()
    print("不相等的元素个数:", int((diff > 0).sum()), "/", diff.numel())
    print("最大差:", float(diff.max()))


if __name__ == "__main__":
    main()
