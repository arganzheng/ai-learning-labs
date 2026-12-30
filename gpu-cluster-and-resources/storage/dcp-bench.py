#!/usr/bin/env python3
"""在一个挂好的目录上对比 dcp.save 与 dcp.async_save 的写入耗时，用来验收 checkpoint 卷。

用法（每个 rank 写 GB_PER_RANK GB 的人造状态，键带 rank 后缀以模拟分片）：
  torchrun --nnodes=$NNODES --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER:29500 \
      dcp-bench.py --path /ckpt/bench --gb-per-rank 4 --threads 4 --rounds 2
输出：每轮 save / async_save 的 stage 时间、总时间、聚合 GB/s（以 rank 0 统计，各 rank 用 barrier 对齐）。
"""
import argparse
import os
import shutil
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemWriter


def make_state(gb: float, rank: int, device: torch.device) -> dict:
    # 每个 rank 的键唯一，DCP 不会跨 rank 去重，因此每个 rank 写自己的全部数据（模拟 FSDP/ZeRO 分片）
    n = int(gb * 1e9 // 2)  # bf16
    chunks = 8
    per = n // chunks
    return {f"shard_r{rank}_{i}": torch.randn(per, dtype=torch.bfloat16, device=device) for i in range(chunks)}


def barrier_time() -> float:
    dist.barrier()
    return time.perf_counter()


def run_sync(state, path, threads):
    writer = FileSystemWriter(path, thread_count=threads, sync_files=True)
    t0 = barrier_time()
    dcp.save(state, storage_writer=writer)
    t1 = barrier_time()
    return t1 - t0


def run_async(state, path, threads):
    writer = FileSystemWriter(path, thread_count=threads, sync_files=True)
    t0 = barrier_time()
    fut = dcp.async_save(state, storage_writer=writer)
    t_stage = time.perf_counter() - t0  # 训练线程被阻塞的时间（stage）
    # v2.16.0：返回 Future 或 AsyncSaveResponse（有 upload_completion）
    upload = getattr(fut, "upload_completion", fut)
    upload.result()
    t1 = barrier_time()
    return t_stage, t1 - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--gb-per-rank", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    # async_save 要求进程组带 CPU 后端
    backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", rank % torch.cuda.device_count()) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    state = make_state(args.gb_per_rank, rank, device)
    total_gb = args.gb_per_rank * world

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    # 先测单文件：只有 rank 0 写一个文件，看单个写入者能到多少
    one = os.path.join(args.path, "single")
    if rank == 0:
        shutil.rmtree(one, ignore_errors=True)
        os.makedirs(one, exist_ok=True)
    t = barrier_time()
    if rank == 0:
        with open(os.path.join(one, "f"), "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
    t = barrier_time() - t
    log(f"world={world} backend={backend} total={total_gb:.1f} GB threads={args.threads} path={args.path}")
    log(f"single file        total={t:7.2f}s  rate={args.gb_per_rank / t:6.2f} GB/s")
    for r in range(args.rounds):
        for mode in ("sync", "async"):
            sub = os.path.join(args.path, f"{mode}-{r}")
            if rank == 0:
                shutil.rmtree(sub, ignore_errors=True)
                os.makedirs(sub, exist_ok=True)
            dist.barrier()
            if mode == "sync":
                t = run_sync(state, sub, args.threads)
                log(f"round {r} sync     total={t:7.2f}s  agg={total_gb / t:6.2f} GB/s")
            else:
                t_stage, t = run_async(state, sub, args.threads)
                log(f"round {r} async    stage={t_stage:6.2f}s  total={t:7.2f}s  agg={total_gb / t:6.2f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
