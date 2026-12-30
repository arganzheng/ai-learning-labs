#!/usr/bin/env python3
"""容器的 CPU 配额用完时，引擎循环会停多久。不需要 GPU，也不需要 vLLM。

文章：https://arganzheng.life/slow-inference-from-ttft-and-tpot-to-root-cause.html 第七章

做法：一个「引擎」进程反复走步，每步用 1 ms CPU 安排活，再睡 7 ms 代表等 GPU，所以平时一步约 8 ms。
同时开 N 个「编译」进程，一直占着 CPU。它们都在同一个容器里，共用一份 CPU 配额。
量引擎每一步的间隔，以及内核记录的限流次数。

    docker run --rm --cpus=2 -v "$PWD":/w -w /w python:3.12-slim python cpu_quota_stall.py

要求 cgroup v2。N 要小于机器的核数，否则测到的是抢核，不是配额；放不下的 N 自动跳过。
"""
import argparse, multiprocessing as mp, os, time


def spin(seconds):
    """真正用掉这么多 CPU 时间（被停住的时间不算）。"""
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def burner(stop):
    while not stop.is_set():
        spin(0.002)


def cpu_stat():
    with open("/sys/fs/cgroup/cpu.stat") as f:
        return {k: int(v) for k, v in (line.split() for line in f)}


def quota_cores():
    quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
    return None if quota == "max" else int(quota) / int(period)


def pct(sorted_values, p):
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def run(n, seconds, plan_ms, gpu_ms):
    stop = mp.Event()
    procs = [mp.Process(target=burner, args=(stop,), daemon=True) for _ in range(n)]
    for p in procs:
        p.start()
    time.sleep(1.0)                                   # 等它们都跑起来
    before, gaps = cpu_stat(), []
    last = time.perf_counter()
    end = last + seconds
    while last < end:
        spin(plan_ms / 1000)
        time.sleep(gpu_ms / 1000)
        now = time.perf_counter()
        gaps.append((now - last) * 1000)
        last = now
    after = cpu_stat()
    stop.set()
    for p in procs:
        p.join(5)
    d = {k: after.get(k, 0) - before.get(k, 0) for k in ("nr_periods", "nr_throttled", "usage_usec")}
    return sorted(gaps), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--burners", default="0,1,2,3,4,6,8,12,16,24,32,64")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--plan-ms", type=float, default=1.0)
    ap.add_argument("--gpu-ms", type=float, default=7.0)
    a = ap.parse_args()
    q, host = quota_cores(), len(os.sched_getaffinity(0))
    print(f"机器可用 {host} 核，配额 {'不限' if q is None else f'{q:g} 核'}，"
          f"每步 {a.plan_ms:g} ms CPU + {a.gpu_ms:g} ms 等待，每组 {a.seconds:g} s")
    print(f"{'编译进程':>6} {'步数':>6} {'P50 ms':>8} {'均值 ms':>8} {'P99 ms':>8} {'最大 ms':>8} "
          f"{'限流周期':>8} {'用掉的核':>8} {'推算停 ms':>9}")
    for n in (int(x) for x in a.burners.split(",")):
        if n >= host:
            print(f"{n:>8} 跳过：要小于机器的 {host} 核")
            continue
        g, d = run(n, a.seconds, a.plan_ms, a.gpu_ms)
        share = d["nr_throttled"] / d["nr_periods"] if d["nr_periods"] else 0
        # 推算：n 个进程同时用，100 ms 的配额 q*100 ms 在 q*100/n ms 时用完
        stall = max(0.0, 100 - q * 100 / n) if q and n else 0.0
        print(f"{n:>8} {len(g):>7} {pct(g, .5):>8.1f} {sum(g) / len(g):>9.1f} {pct(g, .99):>8.1f} "
              f"{g[-1]:>9.1f} {share:>10.0%} {d['usage_usec'] / 1e6 / a.seconds:>10.2f} {stall:>11.1f}", flush=True)


if __name__ == "__main__":
    main()
