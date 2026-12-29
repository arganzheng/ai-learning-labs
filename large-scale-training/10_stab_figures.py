"""《训练稳定性》《训练数据管线》里用 matplotlib 画的三张图；数据来自 10_stab_toys.py（expected/*.json）。

  training-stability-loss-spikes-spike-rollback             三种处置的 loss 与 grad norm
  training-stability-loss-spikes-logit-qkln                 带 / 不带 QK-LayerNorm 的最大 logit
  training-data-pipeline-sample-to-token-packing-vs-padding  补齐与打包的利用率
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plot import C, box, plt, save, text

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE = "#dce9f7"
ORANGE = "#fae6d6"
GREEN = "#dcefe2"
PURPLE = "#eee1f3"
RED = "#f5dede"
GRAY = "#e8e8e8"


def _canvas(w=7.6, h=4.2, xlim=(0, 12), ylim=(0, 6)):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def _label(ax, x, y, s, size=10, color="#111111", ha="center", va="center",
           in_box=None, weight=None, **kw):
    return text(ax, x, y, s, fontsize=size, color=color, ha=ha, va=va,
                in_box=in_box, fontweight=weight, **kw)


def _card(ax, x, y, w, h, s="", fc="white", ec="#777777", size=10, lw=0.9):
    p = box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw)
    if s:
        text(ax, x + w / 2, y + h / 2, s, in_box=p, ha="center", va="center",
             fontsize=size)
    return p


def _arrow(ax, a, b, color="#555555", lw=1.2, ms=11):
    ax.annotate("", xy=b, xytext=a,
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                mutation_scale=ms))


def _load(name):
    return json.load(open(os.path.join(HERE, "expected", name)))


def spike_rollback():
    """不处理、只回退、回退并跳过三条曲线，坏窗口阴影。"""
    d = _load("10_stab_spike_curve.json")
    runs = [("run1", "不处理：照常喂坏 batch", C["blue"], "-", 1.5),
            ("run3", "只回退到 step 140，不跳过", C["red"], ":", 1.8),
            ("run2", "回退到 step 140 + 跳过 150–155", C["orange"], "--", 1.5)]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.8))
    for ax, name, i in ((ax1, "loss", 0), (ax2, "grad norm（clip 前）", 1)):
        ax.axvspan(150, 155, color="#f5dede", alpha=0.6, zorder=0)
        for key, lab, col, ls, lw in runs:
            pts = sorted((int(s), v[i]) for s, v in d[key].items() if 120 <= int(s) <= 240)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=lw, label=lab)
        ax.axvline(140, color="#8a8a8a", lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_ylabel(name, fontsize=10, labelpad=10)
        ax.tick_params(labelsize=10)
        ax.set_xlim(120, 240)
        ax.set_xticks([125, 150, 175, 200, 225])
    ax1.set_yticks([0.01, 0.1, 1, 10])
    ax1.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax2.set_yticks([0.01, 0.1, 1])
    ax2.set_yticklabels(["0.01", "0.1", "1"])
    fig.subplots_adjust(hspace=0.45)
    ax1.legend(fontsize=10, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax2.text(156.5, 2.0, "坏窗口 150–155", fontsize=10, ha="left", va="center", color="#8a3c3c")
    ax2.set_xlabel("step", fontsize=10)
    fig.suptitle("坏 batch（均匀随机 token）注入后的三种处置（toy 实测，2 层 $d$ = 64，CPU）",
                 fontsize=12, fontweight=600)
    save(fig, "training-stability-loss-spikes-spike-rollback")


def logit_qkln():
    """induction 任务下的 logit 增长；左 max|logit|，右 ‖Wq‖·‖Wk‖。"""
    d = _load("10_stab_logit_curve.json")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for key, ax, ttl in (("logit", a1, "max |q·k/√d|"),
                         ("wnorm", a2, "‖Wq‖ · ‖Wk‖")):
        xa = [p[0] for p in d["false"][key]]
        ax.plot(xa, [p[1] for p in d["false"][key]], color=C["red"], lw=1.5,
                label="不带 QK-LN")
        ax.plot(xa, [p[1] for p in d["true"][key]], color=C["blue"], lw=1.5,
                label="带 QK-LN")
        ax.set_ylabel(ttl, fontsize=10)
        ax.set_xlabel("step", fontsize=10)
        ax.tick_params(labelsize=10)
        ax.set_xlim(0, 800)
        ax.set_xticks(range(0, 801, 200))
    a1.axhline(100, color="#8a8a8a", lw=0.9, ls=":")
    a1.text(0.55, 0.04, "~100 经验危险线", transform=a1.transAxes, fontsize=10, color="#555555")
    a1.legend(fontsize=10, frameon=False, loc="upper left")
    a1.set_ylim(0, 780)
    a1.set_yticks([0, 100, 200, 300, 400, 500, 600, 700])
    a2.legend(fontsize=10, frameon=False, loc="upper left")
    a2.set_ylim(0, 800)
    a2.set_yticks([0, 200, 400, 600, 800])
    fig.suptitle("induction 任务：‖Wq‖·‖Wk‖ 随训练一路增大；不带 QK-LN 时 logit 跟着涨过危险线，带上后被钉住（toy 实测）",
                 fontsize=10.5, fontweight=600)
    save(fig, "training-stability-loss-spikes-logit-qkln")


def packing_vs_padding():
    """pad-to-max vs 贪心打包，块图 + 利用率 + 行0 cu_seqlens。"""
    d = _load("10_stab_packing.json")
    lens, bins, cap = d["lens"], d["bins"], d["cap"]
    pad_used, pack_used = d["pad_used"], d["pack_used"]
    tot = sum(lens)
    fig, ax = _canvas(7.6, 4.9, (0, 12), (0, 7.6))
    _label(ax, 6, 7.35, "padding vs packing：12 条长尾序列，容量 4096（toy 实测）",
           12.5, weight="bold")
    x0, w = 1.95, 8.4

    def sx(t):
        return x0 + t / cap * w
    # --- 上：pad-to-max ---
    _label(ax, 1.38, 6.6, "pad-to-max", 10, ha="right", weight="bold")
    from matplotlib.patches import Rectangle
    for i, l in enumerate(lens[:4]):
        y = 6.35 - i * 0.62
        p = _card(ax, sx(0), y, l / cap * w, 0.5, "", fc=BLUE, ec=C["blue"],
                  lw=0.6)
        if l / cap * w > 0.8:
            _label(ax, sx(l / 2), y + 0.25, str(l), 10, in_box=p)
        else:
            _label(ax, sx(0) - 0.25, y + 0.25, str(l), 10, ha="right",
                   color="#333333")
        pw = (max(lens) - l) / cap * w
        _card(ax, sx(l), y, pw, 0.5, "", fc="white", ec="#bbbbbb", lw=0.6)
        ax.add_patch(Rectangle((sx(l), y), pw, 0.5, fc="none", ec="none",
                               hatch="///", lw=0))
    _label(ax, x0, 3.72, f"斜线 = pad；…共 12 行，每行都 pad 到 {max(lens)}", 10, ha="left", color="#333333")
    _label(ax, x0, 3.38, f"利用率 {tot}/{pad_used} = {tot/pad_used*100:.1f}%",
           10, ha="left", weight="bold", color=C["red"])
    # --- 下：贪心打包 ---
    _label(ax, 1.38, 2.7, "贪心打包", 10, ha="right", weight="bold")
    colors = [BLUE, GREEN, ORANGE, PURPLE, "#d5e8d4", "#f9e2ec"]
    for ri, b in enumerate(bins):
        y = 2.55 - ri * 1.05
        x = sx(0)
        narrow = []
        for si, l in enumerate(b):
            wseg = l / cap * w
            p = _card(ax, x, y, wseg, 0.56, "", fc=colors[si % len(colors)],
                      ec="#777777", lw=0.6)
            if wseg > 1.05:
                _label(ax, x + wseg / 2, y + 0.28, str(l), 10, in_box=p)
            else:
                narrow.append((x + wseg / 2, str(l)))
            x += wseg
        rest = cap - sum(b)
        if rest > 0:
            _card(ax, x, y, rest / cap * w, 0.56, "", fc="white",
                  ec="#bbbbbb", lw=0.6)
            ax.add_patch(Rectangle((x, y), rest / cap * w, 0.56, fc="none",
                                   ec="none", hatch="///", lw=0))
            narrow.append((x + rest / cap * w / 2, f"pad {rest}"))
        # 窄段：上方引线，水平推开
        if narrow:
            pos = [c for c, _ in narrow]
            for _ in range(20):
                ok = True
                for i in range(1, len(pos)):
                    if pos[i] < pos[i - 1] + 1.05:
                        pos[i] = pos[i - 1] + 1.05
                        ok = False
                if ok:
                    break
            over = pos[-1] - 11.3
            if over > 0:
                pos = [p - over for p in pos]
            for (cx, lab), px in zip(narrow, pos):
                ax.plot([cx, px], [y + 0.56, y + 0.8], color="#999999", lw=0.7)
                _label(ax, px, y + 0.92, lab, 10)
        _label(ax, sx(cap) + 0.5, y + 0.28, f"行 {ri}", 10, ha="left",
               color="#333333")
    _label(ax, x0, 1.18, f"利用率 {tot}/{pack_used} = {tot/pack_used*100:.1f}%",
           10, ha="left", weight="bold", color=C["green"])
    _label(ax, x0, 0.82, f"行 0：{'+'.join(str(l) for l in bins[0])} = "
           f"{sum(bins[0])}（pad {cap - sum(bins[0])}）", 10, ha="left",
           color="#444444")
    _label(ax, x0, 0.5, f"行 1：{'+'.join(str(l) for l in bins[1])} = "
           f"{sum(bins[1])}（pad {cap - sum(bins[1])}）", 10, ha="left",
           color="#444444")
    row0_cu = [0]
    for l in bins[0]:
        row0_cu.append(row0_cu[-1] + l)
    _label(ax, x0, 0.18, f"行 0 的 cu_seqlens = {row0_cu}\n（每段 position_ids 0..len-1）", 10, ha="left", va="top", color="#333333")
    save(fig, "training-data-pipeline-sample-to-token-packing-vs-padding")


def main():
    for f in (spike_rollback, logit_qkln, packing_vs_padding):
        f()


if __name__ == "__main__":
    main()
