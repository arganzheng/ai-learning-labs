# train-ledger/ckpt/async_dcp.py — torchrun --nproc_per_node 8 ckpt/async_dcp.py --mode {sync,async,async_pinned}
import argparse, os, time
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

class Block(nn.Module):                         # 残差 MLP 块：x + w2(relu(w1(x)))
    def __init__(self, h):
        super().__init__()
        self.w1, self.w2 = nn.Linear(h, 4 * h, bias=False), nn.Linear(4 * h, h, bias=False)
    def forward(self, x):
        return x + self.w2(F.relu(self.w1(x)))

class Model(nn.Module):                         # 24 块、h = 2048、词表 32000，约 9.4 亿参数
    def __init__(self, h=2048, layers=24, vocab=32000):
        super().__init__()
        self.emb = nn.Embedding(vocab, h)
        self.blocks = nn.ModuleList(Block(h) for _ in range(layers))
        self.head = nn.Linear(h, vocab, bias=False)
    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(x)

class AppState(Stateful):
    def __init__(self, model, opt, extra):
        self.model, self.opt, self.extra = model, opt, extra
    def state_dict(self):
        m, o = get_state_dict(self.model, self.opt)
        return {"model": m, "optim": o, **self.extra}
    def load_state_dict(self, sd):
        set_state_dict(self.model, self.opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
        self.extra.update({k: v for k, v in sd.items() if k not in ("model", "optim")})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="async", choices=["sync", "async", "async_pinned"])
    p.add_argument("--out", default="/tmp/ledger_ckpt/step-100")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--save-at", type=int, default=20)
    args = p.parse_args()

    dist.init_process_group("cpu:gloo,cuda:nccl")          # async_save 要求有 CPU 后端
    rank, local = dist.get_rank(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))

    torch.manual_seed(0)
    model = Model().cuda()
    for b in model.blocks:
        fully_shard(b, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    state = {"app": AppState(model, opt, {"step": 0})}

    stager = None
    if args.mode == "async_pinned":
        stager = DefaultStager(StagingOptions(True, True, True, True))    # torchtitan async_with_pinned_mem 的配置

    x = torch.randint(0, 32000, (4, 1024), device="cuda")
    fut, t_block, step_times = None, None, []
    for step in range(1, args.steps + 1):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = model(x).float().logsumexp(-1).mean()
        loss.backward()
        if stager is not None and fut is not None:
            fut.staging_completion.result()                # 等 staging 结束再改参数（torchtitan 放在 optim_step 开头）
        opt.step(); opt.zero_grad()
        torch.cuda.synchronize()                          # 计时，也保证 opt.step 写完了才开始 staging
        step_times.append(time.perf_counter() - t0)

        if step == args.save_at:
            state["app"].extra["step"] = step
            t1 = time.perf_counter()
            if args.mode == "sync":
                dcp.save(state, checkpoint_id=args.out)
            elif args.mode == "async":
                fut = dcp.async_save(state, checkpoint_id=args.out)
            else:
                fut = dcp.async_save(state, checkpoint_id=args.out,
                                     async_checkpointer_type=AsyncCheckpointerType.PROCESS, async_stager=stager)
            t_block = time.perf_counter() - t1
    t_total = None
    if fut is not None:
        t2 = time.perf_counter()
        (fut.upload_completion if hasattr(fut, "upload_completion") else fut).result()
        t_total = t_block + (time.perf_counter() - t2)     # 上界：后台可能早已完成
    if stager is not None:
        stager.close()

    if rank == 0:
        before = sum(step_times[:args.save_at - 1]) / (args.save_at - 1)
        during = sum(step_times[args.save_at:args.save_at + 5]) / 5
        after = sum(step_times[-5:]) / 5
        print(f"mode={args.mode} blocking={t_block:.3f}s total<={t_total if t_total else t_block:.3f}s "
              f"step_before={before*1e3:.1f}ms step_during_save={during*1e3:.1f}ms step_after={after*1e3:.1f}ms "
              f"pinned_host={torch.cuda.host_memory_stats().get('allocated_bytes.current', 0) / 2**30:.2f}GiB")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
