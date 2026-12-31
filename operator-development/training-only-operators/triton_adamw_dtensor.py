"""给自己写的优化器算子注册 DTensor 的切分规则，再在两个进程上走两步，和不切时比。

依赖：torch>=2.6、triton>=3.8；同目录的 triton_adamw.py。
运行：
  没有 GPU：TRITON_INTERPRET=1 torchrun --nproc-per-node 2 triton_adamw_dtensor.py
  有两张卡：torchrun --nproc-per-node 2 triton_adamw_dtensor.py

对应文章：《算子开发（12）：融合优化器》第八章。
"""

import torch
import torch.distributed as dist
import triton
from torch import Tensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.distributed.tensor.experimental import register_sharding

from triton_adamw import adamw_kernel

HP = dict(lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)


@torch.library.custom_op("lab::adamw_one_", mutates_args=("p", "m", "v"))
def adamw_one_(p: Tensor, g: Tensor, m: Tensor, v: Tensor, step: int, *, lr: float, beta1: float,
               beta2: float, eps: float, weight_decay: float, block: int = 1024) -> None:
    n = p.numel()
    adamw_kernel[(triton.cdiv(n, block),)](
        p, g, m, v, n, lr, beta1, beta2, eps, weight_decay,
        1 - beta1**step, (1 - beta2**step) ** 0.5, BLOCK=block)


@register_sharding(torch.ops.lab.adamw_one_.default)
def adamw_one_sharding(p, g, m, v, step, **hyper):
    ok = [([], [Replicate()] * 4)]
    ok += [([], [Shard(d)] * 4) for d in range(len(p.shape))]
    return ok


def main():
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    if cuda:
        torch.cuda.set_device(rank)
    dev = "cuda" if cuda else "cpu"
    mesh = init_device_mesh(dev, (dist.get_world_size(),))
    torch.manual_seed(0)
    p0 = torch.randn(6, 4, device=dev)
    grads = [torch.randn(6, 4, device=dev) for _ in range(2)]

    whole = [p0.clone(), torch.zeros_like(p0), torch.zeros_like(p0)]
    sharded = [distribute_tensor(t.clone(), mesh, [Shard(0)]) for t in whole]
    for step, g in enumerate(grads, start=1):
        adamw_one_(whole[0], g, whole[1], whole[2], step, **HP)
        dg = distribute_tensor(g, mesh, [Shard(0)])
        adamw_one_(sharded[0], dg, sharded[1], sharded[2], step, **HP)
    full = sharded[0].full_tensor()
    if rank == 0:
        print("卡 0 的分片形状：", tuple(sharded[0].to_local().shape))
        print("切开与不切的参数逐位相同：", torch.equal(full, whole[0]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
