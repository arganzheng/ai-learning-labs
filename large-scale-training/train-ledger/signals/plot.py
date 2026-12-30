# train-ledger/signals/plot.py — python plot.py signals/rank0.jsonl [--spike-factor 3] [--window 50]
import argparse, json, statistics

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+"); ap.add_argument("--spike-factor", type=float, default=3.0)
ap.add_argument("--window", type=int, default=50)
a = ap.parse_args()

rows = [json.loads(l) for f in a.files for l in open(f)]
rows.sort(key=lambda r: (r["step"], r["rank"]))
steps = sorted({r["step"] for r in rows})
by = lambda k: [statistics.fmean(r[k] for r in rows if r["step"] == s and r[k] is not None) for s in steps]
loss, gn, pn = by("loss"), by("grad_norm"), by("param_norm")
lg = by("max_attn_logit") if rows[0].get("max_attn_logit") is not None else None
loss_max = [max(r["loss"] for r in rows if r["step"] == s) for s in steps]

# spike 候选：grad norm 超过前 window 步中位数的 spike_factor 倍
spikes = []
for i in range(a.window, len(steps)):
    med = statistics.median(gn[i - a.window:i])
    if gn[i] > a.spike_factor * med:
        spikes.append(steps[i])

print(f"{len(spikes)} spike candidates: {spikes[:20]}{' ...' if len(spikes) > 20 else ''}")

# 四联图：loss 平均与最大、裁剪前 grad norm、param norm、max attention logit；每个候选 spike 一条红色竖线
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
axes[0].plot(steps, loss, label="avg"); axes[0].plot(steps, loss_max, label="max over ranks"); axes[0].legend()
for ax, ys, name in zip(axes, (None, gn, pn, lg), ("loss", "grad norm (pre-clip)", "param norm", "max attention logit")):
    if ys is not None:
        ax.plot(steps, ys)
    ax.set_ylabel(name)
    for s in spikes:
        ax.axvline(s, color="red", lw=0.8)
axes[-1].set_xlabel("step"); fig.tight_layout(); fig.savefig("signals.png", dpi=150)
