# train-ledger/chaos/run_cpu.py：没有 GPU、不用 torchrun，在 CPU 上起 4 个 gloo 进程跑一个演练
# python chaos/run_cpu.py slow_rank | corrupt_grad
import importlib, os, socket, sys
import torch.multiprocessing as mp


def worker(rank, name, world, port):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    importlib.import_module(name).main()


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    mp.spawn(worker, args=(sys.argv[1], 4, port), nprocs=4)
