"""最小的 DDP 作业：建进程组，做一次 all_reduce，再睡一会儿占住卡。没有 GPU，后端用 gloo。"""
import os
import time

import torch
import torch.distributed as dist

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
x = torch.ones(1) * rank
dist.all_reduce(x)
print(f"rank {rank}/{world} on {os.uname().nodename}: all_reduce -> {x.item()}", flush=True)
time.sleep(int(os.environ.get("HOLD", "600")))
dist.destroy_process_group()
