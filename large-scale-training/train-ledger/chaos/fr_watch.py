"""train-ledger/chaos/fr_watch.py — 不等超时，手动让每个 rank 写一份 Flight Recorder 记录（PyTorch 2.16.0）。

训练入口：from fr_watch import start; start("/work/run42/fr_now", "/work/run42/fr_manual", rank)
要取的时候 touch /work/run42/fr_now，每个 rank 约 5 s 内各写一份 rank_<n>，再用 torchfrtrace 分析。
用线程而不用信号处理函数：Python 的信号处理函数要等主线程回到解释器，而 hang 时主线程常停在 C++ 里。
backend 必须写 nccl2，默认是 gloo；旧的 _dump_nccl_trace() 读的是没人写的缓冲。没有在 GPU 上跑过。
"""
import os, threading, time


def _watch(trigger, out_dir, rank):
    from torch._C._distributed_c10d import _dump_fr_trace
    os.makedirs(out_dir, exist_ok=True)
    seen = os.path.getmtime(trigger) if os.path.exists(trigger) else 0.0
    while True:
        time.sleep(5)
        mtime = os.path.getmtime(trigger) if os.path.exists(trigger) else 0.0
        if mtime > seen:
            seen = mtime
            with open(f"{out_dir}/rank_{rank}", "wb") as f:
                f.write(_dump_fr_trace(includeCollectives=True, includeStackTraces=True, onlyActive=False, backend="nccl2"))


def start(trigger, out_dir, rank):
    threading.Thread(target=_watch, args=(trigger, out_dir, rank), daemon=True).start()
