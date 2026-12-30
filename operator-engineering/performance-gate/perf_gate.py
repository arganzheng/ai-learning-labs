"""一个最小的性能门禁：按机型存基线，阈值由重复运行的波动定，退化时以非零状态退出。

用法：
  python perf_gate.py record baseline.json <机型> <提交> <签字人> <run.json> [<run.json> ...]
  python perf_gate.py check  baseline.json <机型> <run.json> [<run.json> ...]

每个 run.json 是一次独立启动的结果，例如 {"avg_latency": 2.10}，数值越小越好。
"""
import json
import os
import sys
from statistics import median

METRIC = "avg_latency"
FLOOR = 0.02        # 阈值下限：至少容忍 2%
MULTIPLIER = 1.5    # 观察到的最大偏差再放宽 1.5 倍
PASS, REGRESSED, NO_BASELINE = 0, 1, 2


def load_runs(paths):
    values = []
    for path in paths:
        with open(path) as f:
            values.append(json.load(f)[METRIC])
    return values


def read_baselines(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def record(path, device, commit, approved_by, runs):
    """写入一条基线。阈值 = max(下限, 各次运行离中位数的最大相对偏差 × 1.5)。"""
    values = load_runs(runs)
    mid = median(values)
    spread = max(abs(v - mid) / mid for v in values)
    baselines = read_baselines(path)
    baselines[device] = {
        "median": mid,
        "tolerance": round(max(FLOOR, spread * MULTIPLIER), 4),
        "runs": len(values),
        "commit": commit,
        "approved_by": approved_by,
    }
    with open(path, "w") as f:
        json.dump(baselines, f, indent=2, ensure_ascii=False)
    print(f"{device}：中位数 {mid:.3f}，最大偏差 {spread:.2%}，"
          f"阈值 {baselines[device]['tolerance']:.2%}")
    return PASS


def check(path, device, runs):
    base = read_baselines(path).get(device)
    if base is None:
        print(f"没有 {device} 的基线：不能当作通过")
        return NO_BASELINE
    now = median(load_runs(runs))
    change = now / base["median"] - 1
    tol = base["tolerance"]
    line = f"{device}：{base['median']:.3f} → {now:.3f}（{change:+.2%}，阈值 ±{tol:.2%}）"
    if change > tol:
        print(line, "退化：不通过")
        return REGRESSED
    if change < -tol:
        print(line, "通过，但比基线快出阈值：请更新基线")
        return PASS
    print(line, "通过")
    return PASS


if __name__ == "__main__":
    mode, path, device, *rest = sys.argv[1:]
    if mode == "record":
        commit, approved_by, *runs = rest
        sys.exit(record(path, device, commit, approved_by, runs))
    sys.exit(check(path, device, rest))
