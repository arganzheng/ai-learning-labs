# train-ledger/chaos/kill_rank.py：rank 3 在第 25 步退出，看 torchrun 重启并从 checkpoint 接着跑
# torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=2 chaos/kill_rank.py --ckpt-dir /tmp/ckpt --timeout-s 60
# 想演练 hang：加 --mode hang（rank 3 不退出，停在 time.sleep），其余 rank 等到超时才会退出
import argparse, datetime, os, time
import torch, torch.distributed as dist
import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=common.CKPT_DIR)
    ap.add_argument("--timeout-s", type=int, default=60)
    ap.add_argument("--mode", choices=["crash", "hang"], default="crash")
    a = ap.parse_args(); common.CKPT_DIR = a.ckpt_dir
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=datetime.timedelta(seconds=a.timeout_s))
    rank, restart = dist.get_rank(), int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    model, opt, step = common.build(); step = common.load_ckpt(model, opt, step)

    def maybe_fail(s):
        if restart == 0 and rank == 3 and s == 25:            # 只在第一次运行时制造故障
            print(f"[rank {rank}] injecting {a.mode} at step {s}", flush=True)
            if a.mode == "hang":
                time.sleep(3600)
            os._exit(1)                                       # 不经 Python 清理，agent 看到退出码 1
    common.train_steps(model, opt, start=step, n=60, ckpt_every=10, hook=maybe_fail)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
