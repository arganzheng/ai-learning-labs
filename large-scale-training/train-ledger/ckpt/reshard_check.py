# train-ledger/ckpt/reshard_check.py — torchrun --nproc_per_node N ckpt/reshard_check.py --tp T --ckpt /tmp/ledger_ckpt/step-100
import argparse, os
import torch, torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from async_dcp import AppState, Model      # 同目录

def build(tp):
    world = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world // tp, tp), mesh_dim_names=("dp", "tp"))
    torch.manual_seed(1)                       # 故意用不同的种子：一切参数都应来自 checkpoint
    model = Model().cuda()
    if tp > 1:
        for b in model.blocks:
            parallelize_module(b, mesh["tp"], {"w1": ColwiseParallel(), "w2": RowwiseParallel()})
    for b in model.blocks:
        fully_shard(b, mesh=mesh["dp"])
    fully_shard(model, mesh=mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--ckpt", required=True)
    args = p.parse_args()
    dist.init_process_group("cpu:gloo,cuda:nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    model, opt = build(args.tp)
    state = {"app": AppState(model, opt, {"step": 0})}
    dcp.load(state, checkpoint_id=args.ckpt)           # 重分片在这里发生：每个本地 DTensor 分片 ∩ 磁盘块

    # 1) 参数一致性：all-gather 成完整张量后与 rank 0 上"参考布局"的 checksum 比较
    full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        digest = {k: (v.double().sum().item(), v.double().abs().sum().item()) for k, v in full.items()}
        ref_path = args.ckpt + ".digest.pt"
        if os.path.exists(ref_path):
            ref = torch.load(ref_path)
            bad = [k for k in digest if not all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(digest[k], ref[k]))]
            print(f"tp={args.tp} step={state['app'].extra['step']} params_checked={len(digest)} mismatched={bad}")
        else:
            torch.save(digest, ref_path)              # 第一次运行（任意布局）写下参考
            print(f"tp={args.tp} wrote reference digest for {len(digest)} tensors")

    # 2) 同一个固定 batch 上前向：不同 --tp 之间的 loss 应在数值噪声内相同（checkpoint 是更新参数之后存的，别拿训练日志里的 loss 比）
    torch.manual_seed(0)
    x = torch.randint(0, 32000, (4, 1024), device="cuda")
    with torch.no_grad():
        loss = model(x).float().logsumexp(-1).mean()
    if dist.get_rank() == 0:
        print(f"tp={args.tp} loss_on_fixed_batch={loss.item():.6f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
