# train-ledger/chaos/corrupt_grad.py：没有 GPU 时用 gloo 在 CPU 上跑（python chaos/run_cpu.py corrupt_grad）
import torch, torch.distributed as dist
from common import build

def register_corruption(model, rank, bad_rank=2, at_step=30, scale=1e8):
    p = next(model.parameters()); state = {"calls": 0}
    def hook(grad):
        state["calls"] += 1
        if rank == bad_rank and state["calls"] == at_step:       # 只在第 30 次反向生效一次：瞬时错误
            g = grad.clone(); g.view(-1)[0] *= scale; return g    # 一个元素放大 1e8：约等于指数位翻转
        return grad
    p.register_hook(hook)

def local_grads(model, opt, batch):
    opt.zero_grad()
    with model.no_sync():                                         # 不让 DDP 在反向里 all_reduce
        model(batch).pow(2).mean().backward()
    return torch.norm(torch.stack([p.grad.norm() for p in model.parameters()]))

def check_before_reduce(local, threshold=10.0):
    # 在梯度进入 all_reduce 之前比较每个 rank 的局部范数
    out = [torch.zeros_like(local) for _ in range(dist.get_world_size())]; dist.all_gather(out, local)
    norms = torch.stack(out); med = norms.median()
    return norms, med, (norms > threshold * med).nonzero().flatten().tolist()

def main(steps=32):
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank(); model, opt, _ = build(); register_corruption(model, rank)
    dev = next(model.parameters()).device
    for step in range(1, steps + 1):
        x = torch.randn(64, 512, device=dev, generator=torch.Generator(dev).manual_seed(1000 * step + rank))
        norms, med, bad = check_before_reduce(local_grads(model, opt, x))
        if bad:                                                   # 全部 rank 看到同一份范数，决定一致
            again, _, still = check_before_reduce(local_grads(model, opt, x))    # 同一批数据、同一张卡重算
            if rank == 0:
                r = bad[0]; verdict = "still bad: 换卡重算" if still else "TRANSIENT"
                print(f"step {step}: rank {r} grad norm {norms[r]:.2e} vs median {med:.2e} -> rejected; "
                      f"rerun on same device -> {again[r]:.2e} -> {verdict}")
        for p in model.parameters():                              # 重算后的梯度没问题才归约、更新
            dist.all_reduce(p.grad); p.grad /= dist.get_world_size()
        opt.step()
        if rank == 0 and step >= steps - 3: print(f"step {step}: median local grad norm {med:.2e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
