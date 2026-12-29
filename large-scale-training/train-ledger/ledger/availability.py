"""train-ledger/ledger/availability.py -- goodput model for long-running training (no torch dependency).

Model
  cluster MTBF          M = M_gpu / N
  checkpoint overhead   delta / tau per unit of useful time (delta = exposed cost of one checkpoint)
  mean detection time   t_detect = h * t_hang + (1 - h) * t_explicit  (h = share of failures that are hangs)
  loss per failure      L = t_detect + t_restart + t_load + tau / 2   (rollback ~ half an interval)
  goodput               G = (1 - L / M) / (1 + delta / tau)
  Young's interval      tau_opt = sqrt(2 * delta * M)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

HOUR = 3600.0


@dataclass(frozen=True)
class Cluster:
    n_gpus: int
    gpu_mtbf_hours: float          # per-GPU MTBF (all failure sources attributed per GPU)

    @property
    def mtbf_s(self) -> float:      # cluster MTBF in seconds
        return self.gpu_mtbf_hours * HOUR / self.n_gpus


@dataclass(frozen=True)
class Recovery:
    t_detect_s: float               # failure -> all ranks know, averaged over failures (see mean_detect_s)
    t_restart_s: float              # process teardown + relaunch + rendezvous + NCCL comm init
    t_load_s: float                 # checkpoint load + warmup to first step
    delta_s: float                  # exposed (training-stalling) cost of one checkpoint


@dataclass(frozen=True)
class Goodput:
    mtbf_s: float
    tau_s: float
    goodput: float
    ckpt_overhead: float            # delta / tau  (fraction of useful time)
    loss_per_failure_s: float
    terms: dict                     # fraction of wall-clock lost to each term
    dominant: str

    def as_row(self) -> str:
        t = self.terms
        return (f"goodput {100*self.goodput:6.2f}%  "
                f"| ckpt {100*t['checkpoint']:5.2f}  detect {100*t['detect']:5.2f}  restart {100*t['restart']:5.2f}  "
                f"load {100*t['load']:5.2f}  rollback {100*t['rollback']:5.2f}  | dominant: {self.dominant}")


def young_interval(delta_s: float, mtbf_s: float) -> float:
    """tau_opt = sqrt(2 * delta * M): minimises delta/tau + tau/(2M)."""
    return math.sqrt(2.0 * delta_s * mtbf_s)


def goodput(cluster: Cluster, rec: Recovery, tau_s: float | None = None) -> Goodput:
    M = cluster.mtbf_s
    tau = tau_s if tau_s is not None else young_interval(rec.delta_s, M)
    L = rec.t_detect_s + rec.t_restart_s + rec.t_load_s + tau / 2.0
    if L >= M:
        raise ValueError(f"loss per failure {L:.0f}s >= cluster MTBF {M:.0f}s: training never makes progress")
    ovh = rec.delta_s / tau
    G = (1.0 - L / M) / (1.0 + ovh)
    # wall-clock fractions: useful G; checkpointing G*ovh; failures L/M split by component
    terms = {
        "checkpoint": G * ovh,
        "detect": rec.t_detect_s / M,
        "restart": rec.t_restart_s / M,
        "load": rec.t_load_s / M,
        "rollback": (tau / 2.0) / M,
    }
    dominant = max(terms, key=terms.get)
    return Goodput(M, tau, G, ovh, L, terms, dominant)


def mean_detect_s(hang_frac: float, t_hang_s: float, t_explicit_s: float) -> float:
    """Only hangs wait for the timeout; crashes and CUDA/NCCL errors are seen within seconds."""
    return hang_frac * t_hang_s + (1.0 - hang_frac) * t_explicit_s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mtbf-hours", type=float, default=50_000.0,
                    help="per-GPU MTBF; Llama 3: 16384 GPUs, 54 days, 419 unexpected interruptions -> ~50,700 h")
    ap.add_argument("--detect-hang", type=float, default=600.0, help="seconds; NCCL watchdog default is 600")
    ap.add_argument("--detect-explicit", type=float, default=5.0, help="seconds; process exit / CUDA error -> agent notices")
    ap.add_argument("--hang-frac", type=float, nargs="+", default=[0.0, 0.017, 0.2, 0.5, 1.0],
                    help="share of failures that are only found by a timeout")
    ap.add_argument("--restart", type=float, default=300.0, help="seconds; process relaunch + rendezvous + NCCL init")
    ap.add_argument("--load", type=float, default=120.0, help="seconds; checkpoint load")
    ap.add_argument("--delta", type=float, default=300.0, help="seconds; exposed checkpoint cost (sync ~minutes, async ~seconds)")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1024, 16384])
    a = ap.parse_args()
    for n in a.gpus:
        c = Cluster(n, a.gpu_mtbf_hours)
        print(f"== {n} GPUs, cluster MTBF {c.mtbf_s/HOUR:.2f} h, tau_opt {young_interval(a.delta, c.mtbf_s)/60:.1f} min; "
              f"hang {a.detect_hang:.0f}s explicit {a.detect_explicit:.0f}s restart {a.restart:.0f}s "
              f"load {a.load:.0f}s delta {a.delta:.0f}s")
        for h in a.hang_frac:
            t_d = mean_detect_s(h, a.detect_hang, a.detect_explicit)
            g = goodput(c, Recovery(t_d, a.restart, a.load, a.delta))
            print(f"  hang {100*h:5.1f}%  Td {t_d:5.0f}s  " + g.as_row())
