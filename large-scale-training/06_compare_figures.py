"""大规模训练工程（06）三框架对比配图。输出 out/compare-f*.svg。"""
import os
from importlib.util import module_from_spec, spec_from_file_location

import matplotlib.patches as patches

from _plot import ARROW_LABEL_SIZE, BOX_TEXT_SIZE, C, box, box_title, plt, save, text

PALETTE = ["#dce9f7", "#dcefe2", "#fae6d6", "#eee1f3", "#e7e7e7"]


def f1():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.set_xlim(0, 7.6); ax.set_ylim(0, 4.3); ax.axis("off")
    rows = [
        ("Megatron\nTP2×PP2×DP2 ZeRO-1", [0.75, 1.50, 0.75, 0.75, 0.75],
         ["bf16\n参数", "fp32\n梯度", "fp32\n主参数", "Adam\nm", "Adam\nv"], "4.50 GB", C["blue"]),
        ("DeepSpeed\nZeRO-3 DP8", [0.375, 0.375, 0.749, 0.749, 0.749],
         ["bf16\n参数", "bf16\n梯度", "fp32\n主参数", "Adam\nm", "Adam\nv"], "3.00 GB", C["orange"]),
        ("torchtitan\nFSDP4×TP2 tied", [0.618, 0.618, 0.618, 0.618],
         ["fp32\n参数＝主参数", "fp32\n梯度", "Adam\nm", "Adam\nv"], "2.47 GB\n不绑定 3.00", C["green"]),
    ]
    y_positions = [3.15, 1.85, 0.55]
    x0, total_w, h = 2.20, 4.20, 0.54
    for (name, vals, segnames, total, accent), y in zip(rows, y_positions):
        text(ax, 2.05, y + h / 2, name, ha="right", va="center", fontsize=10.5, color=accent)
        width_sum = sum(vals)
        x = x0
        n = len(vals)
        for idx, (val, segname) in enumerate(zip(vals, segnames)):
            w = total_w * val / width_sum
            # Same palette meanings across bars: parameter, gradient, master, m, v.
            color_idx = (0, 1, 2, 3, 4)[idx] if n == 5 else (0, 1, 3, 4)[idx]
            color = PALETTE[color_idx]
            seg = patches.Rectangle((x, y), w, h, fc=color, ec="white", lw=1.2)
            ax.add_patch(seg)
            text(ax, x + w / 2, y + h + 0.06, segname, ha="center", va="bottom", fontsize=10)
            text(ax, x + w / 2, y + h / 2, f"{val:g}", ha="center", va="center", fontsize=10, in_box=seg)
            x += w
        text(ax, 6.55, y + h / 2, total, ha="left", va="center", fontsize=10, color=accent)
    text(ax, 3.8, 0.10, "三组的并行配置、DP 组大小和词表绑定都不同，合计不能直接比大小；不含激活与临时 all-gather。", ha="center", va="center", fontsize=10)
    ax.set_title("三个框架各用自己的 8 卡配置：参数相关的常驻显存（GB / 卡，按账本预测）")
    save(fig, "compare-f1-resident-memory")


def f5():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xlim(0, 7.6); ax.set_ylim(0, 4.6); ax.axis("off")
    rows = [
        ("Megatron\nbuffer", [("c", 5, 0), ("B", 6, 1), ("A", 12, 2), ("pad", 1, 4)], [12, 12]),
        ("DeepSpeed\nZeRO-3", [("A", 12, 0), ("B", 6, 1), ("c", 5, 2), ("pad", 1, 4)], [12, 12]),
        ("FSDP1\nFlatParameter", [("A", 12, 0), ("B", 6, 1), ("c", 5, 2), ("pad", 1, 4)], [12, 12]),
        ("FSDP2\nDTensor", [("A", 12, 0), ("B", 6, 1), ("c", 5, 2)], [12, 11]),
    ]
    colors = {"A": PALETTE[0], "B": PALETTE[1], "c": PALETTE[2], "pad": "#bbbbbb"}
    rank_colors = ["#3b6fb6", "#e0812c"]
    x0, cell_w, cell_h = 1.75, 0.19, 0.46
    ys = [3.55, 2.65, 1.75, 0.85]
    for (name, segs, sizes), y in zip(rows, ys):
        text(ax, 1.55, y + cell_h / 2, name, ha="right", va="center", fontsize=10)
        pos = x0
        cursor = 0
        for pname, n, _ in segs:
            for j in range(n):
                # ownership indicated by alternating tint; pad cells stay gray.
                if pname == "pad":
                    fc = rank_colors[1]
                elif name.startswith("DeepSpeed"): 
                    # Each parameter partitions independently; c's final cell is rank1 padding.
                    rank = 0 if j < (n + 1) // 2 else 1
                    fc = rank_colors[rank]
                else:
                    fc = rank_colors[0] if cursor < sizes[0] else rank_colors[1]
                ax.add_patch(patches.Rectangle((pos, y), cell_w, cell_h, fc=colors[pname], ec="white", lw=0.4))
                ax.add_patch(patches.Rectangle((pos, y), cell_w, cell_h, fill=False, ec=fc, lw=1.4))
                pos += cell_w
                cursor += 1
            text(ax, pos - n * cell_w / 2, y + cell_h + 0.08, pname, ha="center", va="bottom", fontsize=10)
        text(ax, 6.5, y + cell_h / 2, f"rank0 {sizes[0]} 个｜rank1 {sizes[1]} 个", ha="left", va="center", fontsize=10)
    text(ax, 3.8, 0.24, "每格 1 个元素；填充色＝属于哪个参数（A/B/c），灰格是 padding；边框色：蓝 = r0、橙 = r1", ha="center", fontsize=10)
    ax.set_title("23 个元素放进两张卡：分片边界取决于容器")
    save(fig, "compare-f5-shard-layouts")


def f6():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.set_xlim(0, 7.6); ax.set_ylim(0, 3.9); ax.axis("off")
    rows = [
        ("Megatron\nTP2×PP2×DP2", "megatron", "色条＝TP 组\nTP [0,1] [2,3] [4,5] [6,7]\nDP [0,2] [1,3] [4,6] [5,7]\nPP [0,4] [1,5] [2,6] [3,7]", C["blue"]),
        ("DeepSpeed\nZeRO-3 DP8", "deepspeed", "色条＝同一 DP 组\nDP [0,1,2,3,4,5,6,7]", C["orange"]),
        ("torchtitan\ndp_shard4×TP2", "torchtitan", "色条＝dp_shard 组\nTP [0,1] [2,3] [4,5] [6,7]\ndp_shard [0,2,4,6] [1,3,5,7]", C["green"]),
    ]
    ys = [2.95, 1.85, 0.75]
    for (name, grouping, desc, color), y in zip(rows, ys):
        text(ax, 0.94, y + 0.27, name, ha="right", va="center", fontsize=10.5, color=color)
        for r in range(8):
            x = 1.16 + r * 0.56
            p = box(ax, x, y, 0.50, 0.55, "", fc="white", ec="#444444", lw=0.8, r=0)
            if grouping == "megatron":
                segment_color = PALETTE[(r // 2) % 4]
            elif grouping == "deepspeed":
                segment_color = PALETTE[2]
            else:
                segment_color = PALETTE[0] if r % 2 == 0 else PALETTE[1]
            box(ax, x + 0.05, y + 0.38, 0.40, 0.09, "", fc=segment_color, ec=segment_color, r=0)
            text(ax, x + 0.25, y + 0.19, f"{r}", in_box=p, ha="center", va="center", fontsize=10)
        text(ax, 5.78, y + 0.27, desc, ha="left", va="center", fontsize=10, color=color)
    ax.set_title("8 张卡，三种分组：组名告诉你哪些 rank 一起通信")
    save(fig, "compare-f6-process-groups")


if __name__ == "__main__":
    f1(); f5(); f6()
