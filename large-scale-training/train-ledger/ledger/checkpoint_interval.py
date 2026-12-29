# train-ledger/ledger/checkpoint_interval.py — Young 公式与每次故障的平均回退（无 torch 依赖）
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointPlan:
    delta_s: float      # 一次 checkpoint 让训练停下的时间 δ（秒）；异步保存时只算阻塞部分
    mtbf_s: float       # 集群平均故障间隔 M（秒）
    interval_s: float   # 保存间隔 τ（秒）

    @property
    def overhead(self) -> float:
        """训练时间中被 checkpoint 与回退吃掉的比例：δ/τ + τ/(2M)。"""
        return self.delta_s / self.interval_s + self.interval_s / (2 * self.mtbf_s)

    @property
    def expected_lost_work_s(self) -> float:
        """每次故障平均丢掉的已完成工作：故障均匀落在区间内，期望为 τ/2。"""
        return self.interval_s / 2


def young_interval(delta_s: float, mtbf_s: float) -> float:
    """Young (1974)：τ_opt = sqrt(2 δ M)。"""
    return math.sqrt(2.0 * delta_s * mtbf_s)


def daly_interval(delta_s: float, mtbf_s: float) -> float:
    """Daly (2006) 的一阶式，取重启时间 R = 0：τ_opt = sqrt(2 δ M) - δ（δ ≪ M 时与 Young 几乎一致）。"""
    return math.sqrt(2.0 * delta_s * mtbf_s) - delta_s


def cluster_mtbf_s(per_gpu_mtbf_hours: float, n_gpu: int) -> float:
    """单卡 MTBF 除以卡数（独立故障假设）。"""
    return per_gpu_mtbf_hours * 3600.0 / n_gpu


GPU_MTBF_HOURS = 50_000        # Llama 3：16K 卡、54 天、419 次意外中断 → 约 3.09 h 一次，折合单卡约 5 万小时
DELTAS = [(1140, "5.7 TB 由一个 rank 写，5 GB/s"), (300, "分片写，慢存储，聚合约 19 GB/s"),
          (57, "分片写，100 GB/s"), (11, "分片写，500 GB/s"), (10, "异步保存，保守的假设"),
          (6, "分片写，1 TB/s"), (2, "异步保存，乐观的假设")]


def report() -> None:
    clusters = [cluster_mtbf_s(GPU_MTBF_HOURS, n) for n in (16384, 1024)]
    print(f"Llama 3 实测 M = 54 × 24 / 419 = {54 * 24 / 419:.2f} h；"
          f"单卡 {GPU_MTBF_HOURS} h：16384 卡 M = {clusters[0] / 3600:.2f} h，1024 卡 M = {clusters[1] / 3600:.1f} h")
    print("              16384 卡                        1024 卡")
    print("  δ(s)   τ_opt(min)  最小浪费  每天次数   τ_opt(min)  最小浪费  每天次数   δ 是怎么来的")
    for delta, why in DELTAS:
        cells = []
        for m in clusters:
            tau = young_interval(delta, m)
            cells.append(f"{tau / 60:10.1f}  {CheckpointPlan(delta, m, tau).overhead:8.1%}  {86400 / tau:8.0f}")
        print(f"{delta:6d}   " + "   ".join(cells) + f"   {why}")


if __name__ == "__main__":
    report()
