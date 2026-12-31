# https://arganzheng.life/performance-diagnosis-bounds-and-elimination.html 第四章
"""给训练的一步分段计时，各段加上剩余等于总时间。CPU 上也能跑：python step_timer.py"""
import time
import torch
from torch.utils.data import DataLoader, TensorDataset


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()          # 等已经提交的 kernel 全部做完
    return time.perf_counter()


def main(total_steps=101, every=50):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1)).to(dev)
    model = lambda b: net(b[0].to(dev)).square().mean()
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.randn(total_steps * 64, 256)), batch_size=64)
    after_step = lambda step, loss: None      # 学习率、日志、checkpoint 放在这里
    it = iter(loader)
    for step in range(total_steps):
        if step % every:
            loss = model(next(it)); loss.backward()
            optimizer.step(); optimizer.zero_grad(); after_step(step, loss)
            continue
        t0 = now(); batch = next(it)
        t1 = now(); loss = model(batch)
        t2 = now(); loss.backward()                           # DDP 的梯度同步也在里面
        t3 = now(); optimizer.step(); optimizer.zero_grad()
        t4 = now(); after_step(step, loss)
        total = now() - t0
        seg = {"data": t1 - t0, "fwd": t2 - t1, "bwd+comm": t3 - t2, "opt": t4 - t3}
        rest = total - sum(seg.values())
        assert -1e-6 < rest < total
        print(f"step={step} total={total:.4f} rest={rest:.4f}", *(f"{k}={v:.4f}" for k, v in seg.items()))


if __name__ == "__main__":
    main()
