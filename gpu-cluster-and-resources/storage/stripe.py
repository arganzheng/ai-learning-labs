"""一次 checkpoint 写到并行文件系统要多久：由最忙的那台存储目标决定。只用标准库，是推算，不是实测。

python stripe.py                                       # 复现文中的表
python stripe.py --total-gb 5700 --files 1024 --targets 64 --gbps 5
"""
import argparse
import random


def busiest(files, targets, count, spread, rng):
    """每个文件切成 count 份，放到 count 个不同的目标上；返回最忙目标分到的份数。"""
    load = [0] * targets
    for f in range(files):
        if spread == "even":
            picks = [(f * count + i) % targets for i in range(count)]
        else:
            picks = rng.sample(range(targets), count)
        for t in picks:
            load[t] += 1
    return max(load)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-gb", type=float, default=1000)
    ap.add_argument("--files", type=int, default=64)
    ap.add_argument("--targets", type=int, default=16)
    ap.add_argument("--gbps", type=float, default=1.25, help="每个存储目标的写带宽，GB/s")
    ap.add_argument("--trials", type=int, default=2000)
    a = ap.parse_args()
    rng = random.Random(0)
    print(f"{a.total_gb:.0f} GB，{a.targets} 个存储目标 × {a.gbps} GB/s，聚合 {a.targets * a.gbps:.1f} GB/s")
    print(f"{'文件数':>4} {'条带数':>4} {'均匀铺开':>10} {'随机落点（平均）':>12}")
    counts = [c for c in (1, 2, 4, 8, 16, 32, 64) if c <= a.targets]
    for files in (1, a.files):
        for c in counts:
            piece = a.total_gb / files / c
            even = busiest(files, a.targets, c, "even", rng) * piece / a.gbps
            n = a.trials if files > 1 else 1
            rand = sum(busiest(files, a.targets, c, "random", rng) for _ in range(n)) / n * piece / a.gbps
            print(f"{files:>6} {c:>6} {even:>10.0f} s {rand:>12.0f} s")


if __name__ == "__main__":
    main()
