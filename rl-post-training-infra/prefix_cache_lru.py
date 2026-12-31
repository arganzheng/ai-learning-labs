"""一张卡上多条 agent 轨迹的前缀缓存命中率模拟。

一条轨迹 20 轮：每轮上下文加 2K token，生成 10 秒，等环境若干秒。上一轮的 KV 若还在池里，
下一轮只算新增的；池子不够时按 LRU 逐出（最久没用的轨迹，从它的尾部开始）。
只模拟占用与逐出，不模拟 prefill 本身的时间。

用法：python3 prefix_cache_lru.py [--pool-gb 50] [--gen 10] [--env 30]
"""
import argparse
import heapq
import random

KIB_PER_TOKEN = 128          # Llama-3-8B，bf16
ROUNDS, STEP_K = 20, 2       # 轮数；每轮新增的上下文（K token）
WARM, TOTAL = 4000, 24000    # 前 4000 秒不计入统计；共模拟 24000 秒


def hit_rate(n, pool_k, gen, draw_wait, seed):
    """n 条轨迹轮流使用 pool_k（K token）的池子，返回命中的 token 占 prefill 总量的比例。"""
    rng = random.Random(seed)
    kv, last_used = {}, {}   # 等环境的轨迹：留在池里的 K token、上次用完的时刻
    busy = {}                # 正在生成的轨迹：占着的 K token，不能逐出
    events, next_id, hit, asked = [], n, 0, 0
    for i in range(n):       # 开始时刻与轮次都错开
        heapq.heappush(events, (rng.random() * 800, "start", i, rng.randrange(ROUNDS)))

    while events:
        t, kind, i, r = heapq.heappop(events)
        if t > TOTAL:
            break
        if kind == "start":
            ctx = (r + 1) * STEP_K
            need = ctx + 1                             # 多留 1K 给这一轮要写的 token
            cached = min(kv.pop(i, 0), ctx)
            last_used.pop(i, None)
            over = sum(kv.values()) + sum(busy.values()) + need - pool_k
            while over > 0 and kv:                     # LRU 逐出
                victim = min(kv, key=last_used.get)
                cut = min(over, kv[victim])
                kv[victim] -= cut
                over -= cut
                if kv[victim] <= 0:
                    del kv[victim], last_used[victim]
            if sum(busy.values()) + need > pool_k:     # 全被正在生成的占满，1 秒后再试
                kv[i], last_used[i] = cached, t
                heapq.heappush(events, (t + 1, "start", i, r))
                continue
            if t > WARM:
                hit += cached
                asked += ctx
            busy[i] = need
            heapq.heappush(events, (t + gen, "stop", i, r))
        else:
            ctx = busy.pop(i)
            if r + 1 == ROUNDS:                        # 做完，换一条新轨迹
                heapq.heappush(events, (t, "start", next_id, 0))
                next_id += 1
            else:
                kv[i], last_used[i] = ctx - 1, t
                heapq.heappush(events, (t + draw_wait(rng), "start", i, r + 1))
    return hit / asked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool-gb", type=float, default=50, help="一张卡的 KV 池")
    p.add_argument("--gen", type=float, default=10, help="每轮生成的秒数")
    p.add_argument("--env", type=float, default=30, help="每轮等环境的秒数")
    a = p.parse_args()
    pool_k = int(a.pool_gb * 1e9 / (KIB_PER_TOKEN * 1024) / 1000)
    waits = [
        (f"固定 {a.env:g} s", lambda rng: a.env),
        (f"指数分布，平均 {a.env:g} s", lambda rng: rng.expovariate(1 / a.env)),
        (f"1/4 等 {a.env:g} s，其余 1 s", lambda rng: a.env if rng.random() < 0.25 else 1.0),
    ]
    counts = (56, 40, 30, 25, 20, 15, 10)
    print(f"KV 池 {a.pool_gb:g} GB = {pool_k} K token；一条轨迹平均 {STEP_K * (ROUNDS + 1) / 2:g} K")
    print("每卡轨迹数  " + "".join(f"{n:>6}" for n in counts))
    for name, draw in waits:
        rates = [sum(hit_rate(n, pool_k, a.gen, draw, s) for s in range(3)) / 3 for n in counts]
        print("".join(f"{x:>6.0%}" for x in rates) + f"   等环境：{name}")


if __name__ == "__main__":
    main()
