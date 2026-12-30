# https://arganzheng.life/slow-training-from-step-time-to-root-cause.html
import torch, torch.distributed as dist

def compare_ranks(step, t_data, t_fwd):
    mine = torch.tensor([t_data, t_fwd], device="cuda" if torch.cuda.is_available() else "cpu")
    all_ = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(all_, mine)
    if dist.get_rank() == 0:
        t = torch.stack(all_).cpu()
        for name, col in (("data", t[:, 0]), ("fwd", t[:, 1])):
            med = col.median(); top = col.topk(3)
            print(step, name, f"中位 {med:.4f}",
                  [(int(i), f"{v / med:.3f}x") for v, i in zip(top.values, top.indices)])


if __name__ == "__main__":        # torchrun --nproc-per-node 4 compare_ranks.py：不用 GPU，rank 2 故意慢 25%
    dist.init_process_group("gloo" if not torch.cuda.is_available() else "nccl")
    compare_ranks(50, 0.002, 0.100 * (1.25 if dist.get_rank() == 2 else 1.0))
    dist.destroy_process_group()
