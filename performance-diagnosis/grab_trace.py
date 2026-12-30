# https://arganzheng.life/slow-training-from-step-time-to-root-cause.html 第三章
"""训练不停，从外面抓某几个 rank 的时间线。要 PyTorch 2.16.0、jinja2、aiohttp；CPU 上也能跑：

    torchrun --nproc-per-node 2 grab_trace.py

每个 rank 打开调试服务，然后一直「训练」（rank 1 故意多睡一会儿）；rank 0 起一个线程扮演运维，
向两个 rank 的服务各发一次请求，存下 trace，并确认里面有这个 rank 自己的算子。
"""
import json, os, threading, time, urllib.request
import torch, torch.distributed as dist
from torch.distributed.debug import start_debug_server, stop_debug_server

BASE = 26000


def grab(rank, seconds, path, errors):
    try:
        url = f"http://127.0.0.1:{BASE + rank}/handler/torch_profile?duration={seconds}"
        body = urllib.request.urlopen(urllib.request.Request(url, data=b"", method="POST"), timeout=60).read()
        open(path, "wb").write(body)
        names = [e.get("name", "") for e in json.loads(body)["traceEvents"]]
        n = sum(x == "aten::mm" for x in names)
        print(f"rank {rank}: {len(body) / 1e6:.1f} MB, aten::mm {n} 次", flush=True)
        assert n > 0, "trace 里没有训练线程的算子"
    except Exception as e:
        errors.append(f"rank {rank}: {e!r}")


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    start_debug_server(port=25999, worker_port=BASE + int(os.environ["LOCAL_RANK"]), start_method="spawn")
    dist.barrier()
    errors, done = [], torch.zeros(1)
    if rank == 0:
        def operator():
            ts = [threading.Thread(target=grab, args=(r, 2, f"rank{r}.json", errors)) for r in range(dist.get_world_size())]
            [t.start() for t in ts]; [t.join() for t in ts]
            done.fill_(1)
        threading.Thread(target=operator, daemon=True).start()
    a, steps = torch.randn(256, 256), 0
    while True:                                 # 训练循环，全程没有停
        a = torch.tanh(a @ a.T / 256)
        time.sleep(0.03 if rank == 1 else 0.01)
        flag = done.clone(); dist.broadcast(flag, 0); steps += 1
        if flag.item():
            break
    print(f"rank {rank}: 抓取期间一共走了 {steps} 步", flush=True)
    stop_debug_server() if rank == 0 else None
    dist.destroy_process_group()
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
