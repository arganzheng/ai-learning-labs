"""不排序过滤的三处细节：先用均值和标准差甩掉大多数、相等的数数着留、先抽再核对时的中点。

对应文章《算子开发：采样算子——每步按请求选实现》第四章。
规则照 vLLM v0.35.0 的 topk_topp_triton.py 与 FlashInfer 0.7.6.post1 的 sampling.cuh 写成纯 Python，
不 import vLLM / FlashInfer，不启动 GPU kernel。

依赖：只要标准库。
运行：python threshold_details.py（无参数；固定了种子，重跑输出不变）
"""
import math
import random
import statistics

INF = float("inf")


def pre_cut(row, k, z, sample=8192):
    """看前 sample 个数的均值和标准差，估一个偏低的门槛，把超过它的抄出来。z：查表得到的倍数。"""
    head = [v for v in row[:sample] if v > -INF]
    avg, std = statistics.fmean(head), statistics.pstdev(head)
    pivot = avg + std * (z - 0.15 * abs(z))            # 有意估低 15%，宁可多抄几个
    buf = [(v, i) for i, v in enumerate(row) if v > pivot]
    return avg, std, pivot, buf, len(buf) > k          # 抄出来的不够 k 个，就退回去扫整行


def find_kth(row, k, max_rounds=18, log=None):
    """三分法。返回（门槛, 等于门槛的留几个）；相等的数把门槛两边隔不开时，数着留。"""
    vals = [v for v in row if v > -INF]
    if len(vals) <= k:
        return -INF, 0
    lo, hi = min(vals), max(vals)
    for _ in range(max_rounds):
        for pivot in (lo + (hi - lo) / 3, lo + (hi - lo) * 2 / 3):
            above = [v for v in vals if v > pivot]
            n = len(above)
            if n >= k:
                small = min(above)
                dup = above.count(small)
                if log is not None:
                    log.append((pivot, n, small, dup))
                if n - dup < k:                        # 去掉最小的那几个就不够 k 个了：找到了
                    return small, dup - (n - k)
                lo = pivot
            else:
                if log is not None:
                    log.append((pivot, n, None, 0))
                hi = pivot
                break
    return lo, 0


def keep_exact(row, k):
    t, keep = find_kth(row, k)
    out = []
    for v in row:
        if v == t and keep > 0:
            out.append(v); keep -= 1
        else:
            out.append(v if v > t else None)
    return out


def sample_then_check(probs, k, p, draws, midpoint=True, log=None):
    low, high, total, rounds = 0.0, 1.0, 1.0, 0
    while True:
        rounds += 1
        u, acc = next(draws) * total, 0.0
        for i, q in enumerate(probs):
            if q > low:
                acc, x = acc + q, i
                if acc > u:
                    break
        mid = (probs[x] + high) / 2
        bigger = [q for q in probs if q > probs[x]]
        above = [q for q in probs if q > mid]
        ok = len(bigger) < k and sum(bigger) < p
        jump = midpoint and not (len(above) < k and sum(above) < p)
        if log is not None:
            log.append((low, x, probs[x], sum(bigger), None if ok else mid, sum(above), "留下" if ok else ("跳到中点" if jump else "跳到抽中的概率")))
        if ok:
            return x, rounds
        if not jump:
            low, high, total = probs[x], mid if midpoint else high, sum(bigger)
        else:
            low, total = mid, sum(above)


def main():
    print("== 1. 先甩掉大多数（12 个词，k = 2；倍数查表得 0.945）==")
    row = [0.3, -0.5, 4.0, 0.1, -1.0, 0.6, 3.1, -0.2, 1.9, 0.0, -0.7, 0.4]
    avg, std, pivot, buf, ok = pre_cut(row, 2, 0.945)
    print(f"均值 {avg:.2f}，标准差 {std:.2f}，估的门槛 {pivot:.2f}")
    print("抄出来", [(i, v) for v, i in buf], "够 2 个：", ok)
    inside = [v for v, _ in buf]
    t, keep = find_kth(inside, 2)
    print("在这 %d 个里找到门槛 %s，等于它的留 %d 个" % (len(inside), t, keep))

    print("== 2. 相等的数（k = 3）==")
    row, log = [4.0, 3.0, 2.0, 2.0, 2.0, 1.0], []
    print("门槛与留几个", find_kth(row, 3, log=log))
    for pivot, n, small, dup in log:
        print(f"  大于 {pivot:.2f} 的有 {n} 个" + (f"，其中最小的是 {small}，有 {dup} 个" if small is not None else ""))
    print("数着留      ", keep_exact(row, 3))
    kth = sorted(row)[-3]
    print("排序版 v<kth", [None if v < kth else v for v in row])

    print("== 3. 中点什么时候起作用（10 个词，top-p = 0.6）==")
    probs = [0.30, 0.24, 0.16, 0.08, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01]
    for mid_on in (False, True):
        log = []
        x, n = sample_then_check(probs, 10, 0.6, iter([0.995, 0.990, 0.985, 0.975, 0.96, 0.94, 0.9, 0.85, 0.6, 0.3]), mid_on, log)
        print("用中点" if mid_on else "不用中点", "→ 词", x, "共", n, "轮")
        for low, i, q, s, mid, sa, what in log:
            print(f"  low = {low:.3f}，抽到词 {i}（{q:.2f}），比它大的加起来 {s:.2f}"
                  + (f"；中点 {mid:.3f}，比中点大的加起来 {sa:.2f}" if mid is not None and mid_on else "") + f" → {what if mid_on or what == '留下' else '跳到抽中的概率'}")

    print("== 4. 随机抽时中点省多少（2000 个词，概率正比于 1/名次，各 400 次）==")
    w = [1 / (i + 1) for i in range(2000)]
    probs = [v / sum(w) for v in w]
    for p in (0.9, 0.5, 0.1):
        res = []
        for mid_on in (False, True):
            rng = random.Random(0)
            c = [sample_then_check(probs, 2000, p, iter(rng.random, 2), mid_on)[1] for _ in range(400)]
            res.append(f"平均 {sum(c) / len(c):.2f} 轮、最多 {max(c)} 轮")
        print(f"top-p = {p}：不用中点{res[0]}；用中点{res[1]}")


if __name__ == "__main__":
    main()
