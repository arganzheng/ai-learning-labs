# train-ledger/chaos/common.py：几个演练共用的小模型、训练循环与 checkpoint
import os
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CKPT_DIR = "/tmp/ckpt"          # kill_rank.py 用 --ckpt-dir 改


def build():
    """4 层 512 × 512 的 Linear，DDP；有 GPU 用 GPU，没有就在 CPU 上（每进程一个线程）。"""
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(512, 512) for _ in range(4)])
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        model.cuda()
    else:
        torch.set_num_threads(1)
    model = DDP(model)
    return model, torch.optim.SGD(model.parameters(), lr=1e-3), 0


def save_ckpt(model, opt, step):
    if dist.get_rank() == 0:                                  # 各 rank 状态相同，一份就够；先写临时文件再改名
        os.makedirs(CKPT_DIR, exist_ok=True)
        path = os.path.join(CKPT_DIR, "latest.pt")
        torch.save({"model": model.module.state_dict(), "opt": opt.state_dict(), "step": step}, path + ".tmp")
        os.replace(path + ".tmp", path)
    dist.barrier()


def load_ckpt(model, opt, step):
    path = os.path.join(CKPT_DIR, "latest.pt")
    if not os.path.exists(path):
        return step
    sd = torch.load(path, map_location=next(model.parameters()).device)
    model.module.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"])
    if dist.get_rank() == 0:
        print(f"loading checkpoint at step {sd['step']}", flush=True)
    return sd["step"]


def train_steps(model, opt, start, n, ckpt_every, hook=lambda step: None):
    dev = next(model.parameters()).device
    for step in range(start + 1, n + 1):
        hook(step)
        # 数据只由 step 与 rank 决定，重启后从 start + 1 接着取，不用另存随机数状态
        x = torch.randn(64, 512, device=dev, generator=torch.Generator(dev).manual_seed(1000 * step + dist.get_rank()))
        loss = model(x).pow(2).mean(); loss.backward()
        opt.step(); opt.zero_grad()
        if step == start + 1 and start and dist.get_rank() == 0:
            print(f"resumed: step {step} loss {loss.item():.6f}", flush=True)
        if step % ckpt_every == 0:
            save_ckpt(model, opt, step)
    if dist.get_rank() == 0:
        print(f"step {n} loss {loss.item():.6f}", flush=True)
