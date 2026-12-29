# train-ledger/chaos/slow_rank.py：没有 GPU 时用 gloo 在 CPU 上跑（python chaos/run_cpu.py slow_rank）
import statistics, time
import torch, torch.distributed as dist
from common import build

def spin(ms):                                                   # 忙等：time.sleep 的唤醒时刻不准
    t = time.perf_counter()
    while (time.perf_counter() - t) * 1e3 < ms: pass

class StepTimer:
    """每个 rank 量自己的计算时间：从 step 开头到最后一个梯度算完。"""
    def __init__(self, model):
        self.cuda = torch.cuda.is_available()
        self.t0, self.ready, self.back = (torch.cuda.Event(enable_timing=True) if self.cuda else [0.0] for _ in range(3))
        for p in model.parameters():
            p.register_hook(lambda g: self.mark(self.ready))    # 每算完一个梯度就重记一次，留下的是最后一个
    def mark(self, e):
        if self.cuda: e.record()
        else: e[0] = time.perf_counter()
    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b[0] - a[0]) * 1e3

def timed_step(model, opt, batch, t):
    t.mark(t.t0); model(batch).pow(2).mean().backward(); t.mark(t.back)   # DDP：backward 返回前要等全部 all_reduce
    opt.step(); opt.zero_grad()
    if t.cuda: torch.cuda.synchronize()
    return t.ms(t.t0, t.ready), t.ms(t.ready, t.back)            # 计算；等通信

def report(rows):                                                # rows：若干步的 (compute, wait)
    med = torch.tensor([statistics.median(c) for c in zip(*rows)], device="cuda" if torch.cuda.is_available() else "cpu")
    out = [torch.zeros_like(med) for _ in range(dist.get_world_size())]; dist.all_gather(out, med)
    if dist.get_rank() == 0:
        mid = statistics.median(o[0].item() for o in out)
        for r, (c, w) in enumerate(o.tolist() for o in out):
            print(f"rank {r}: compute {c:6.1f} ms  wait {w:6.1f} ms  sum {c + w:6.1f} ms{'  <-- straggler' if c > 1.2 * mid else ''}")

def main(slow_rank=2, ms=50, steps=14):
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    model, opt, _ = build(); t = StepTimer(model)
    if dist.get_rank() == slow_rank:
        model.module[1].register_forward_pre_hook(lambda m, i: spin(ms))   # CPU 侧拖 50 ms，GPU 随之空转
    x = torch.randn(64, 512, device=next(model.parameters()).device)
    rows = [timed_step(model, opt, x, t) for _ in range(steps)]
    report(rows[2:]); dist.destroy_process_group()

if __name__ == "__main__":
    main()
