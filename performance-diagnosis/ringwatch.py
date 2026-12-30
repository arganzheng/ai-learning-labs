# https://arganzheng.life/hangs-and-intermittent-stalls.html
import collections, json, statistics, sys, threading, time, traceback
import torch, torch.distributed as dist

class RingWatch:
    def __init__(self, rank, out, seconds=30, every=0.1, factor=1.5):
        self.rank, self.out, self.every, self.factor = rank, out, every, factor
        self.buf = collections.deque(maxlen=int(seconds / every))
        self.steps = collections.deque(maxlen=200)
        self.main = threading.main_thread().ident
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            frame = sys._current_frames().get(self.main)
            self.buf.append({
                "t": time.time(),
                "stack": traceback.format_stack(frame)[-6:] if frame else [],
                "cpu": open("/sys/fs/cgroup/cpu.stat").read(),
                "net_rx": next(l for l in open("/proc/softirqs") if "NET_RX" in l),
            })
            time.sleep(self.every)

    def step_done(self, step, seconds):
        slow = len(self.steps) >= 50 and seconds > self.factor * statistics.median(self.steps)
        self.steps.append(seconds)
        flag = torch.tensor([float(slow)], device="cuda" if torch.cuda.is_available() else "cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)          # 有一个 rank 觉得慢，就全体保存
        if flag.item():
            with open(f"{self.out}/step{step}_rank{self.rank}.json", "w") as f:
                json.dump({"step": step, "seconds": seconds, "ring": list(self.buf)}, f)


if __name__ == "__main__":        # torchrun --nproc-per-node 4 ringwatch.py <输出目录>：rank 1 在第 70 步慢下来
    import os
    dist.init_process_group("gloo" if not torch.cuda.is_available() else "nccl")
    rank = dist.get_rank()
    os.makedirs(sys.argv[1], exist_ok=True)
    w = RingWatch(rank, sys.argv[1])
    for step in range(80):
        t = time.perf_counter()
        time.sleep(0.5 if step == 70 and rank == 1 else 0.02)
        dist.barrier()                                   # 一个慢，大家都等
        w.step_done(step, time.perf_counter() - t)
    dist.destroy_process_group()
