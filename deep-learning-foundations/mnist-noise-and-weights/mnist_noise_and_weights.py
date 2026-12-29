"""MNIST 两层 MLP（784-256-10）：均匀噪声图上的最大概率，以及第一层权重长什么样。

    python mnist_noise_and_weights.py | tee output.txt

输出：w1_trained.npy / w1_init.npy（[8, 28, 28]）与 w1_trained.png / w1_init.png，写在本目录。
"""
import os
import platform
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from _plot import plt  # noqa: E402
from dlf import data  # noqa: E402

SEEDS, EPOCHS, BATCH, LR, NOISE_SEED, N_NOISE, TOP = (0, 1, 2), 10, 128, 0.1, 123, 1000, 8


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def plot_weights(w, units, title, name):
    vmax = np.abs(w).max()
    fig, axes = plt.subplots(1, len(units), figsize=(10, 2.0))
    for ax, unit, img in zip(axes, units, w):
        im = ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"单元 {unit}", fontsize=10.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    fig.suptitle(title, fontsize=11)
    fig.savefig(os.path.join(HERE, name), dpi=150)
    plt.close(fig)


def main():
    print(f"机器：{cpu_name()}，{os.cpu_count()} 核")
    print(f"系统：{platform.platform()}")
    print(f"Python {platform.python_version()}，PyTorch {torch.__version__}，NumPy {np.__version__}")
    print(f"device cpu，torch 线程数 {torch.get_num_threads()}")

    t_all = time.time()
    X, y = (torch.from_numpy(a.copy()) for a in data.load_mnist("train"))
    Xt, yt = (torch.from_numpy(a.copy()) for a in data.load_mnist("test"))
    noise = torch.rand(N_NOISE, 784, generator=torch.Generator().manual_seed(NOISE_SEED))
    print(f"数据：训练 {len(X)}、测试 {len(Xt)}，像素 / 255，范围 [{X.min():.0f}, {X.max():.0f}]")
    print(f"噪声图：{N_NOISE} 张，[0, 1) 均匀分布，种子 {NOISE_SEED}，均值 {noise.mean():.4f}")
    print(f"训练：784 → 256（ReLU）→ 10，交叉熵，SGD lr={LR}，batch {BATCH}，{EPOCHS} epoch")

    for seed in SEEDS:
        print(f"\n======== 种子 {seed} ========")
        t0 = time.time()
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
        w1_init = model[0].weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        shuffle = torch.Generator().manual_seed(seed)
        for epoch in range(1, EPOCHS + 1):
            total = 0.0
            for idx in torch.randperm(len(X), generator=shuffle).split(BATCH):
                loss = F.cross_entropy(model(X[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            with torch.no_grad():
                acc = (model(Xt).argmax(1) == yt).float().mean().item()
            print(f"  epoch {epoch:2d}: train loss {total / len(X):.4f}，测试准确率 {acc * 100:.2f}%")
        print(f"  最终测试准确率 {acc * 100:.2f}%，训练耗时 {time.time() - t0:.1f} s")

        with torch.no_grad():
            p_noise = F.softmax(model(noise), dim=1)
            p_test = F.softmax(model(Xt), dim=1)
        top = p_noise.max(1).values.numpy()
        counts = torch.bincount(p_noise.argmax(1), minlength=10).tolist()
        print(f"  噪声图最大概率：平均 {top.mean():.4f}，中位数 {np.median(top):.4f}，> 0.9 的比例 {(top > 0.9).mean():.3f}")
        print(f"  噪声图预测类别分布（类别 0–9）：{counts}")
        print(f"  第 0 张噪声图的 10 个概率：[{', '.join(f'{p:.4f}' for p in p_noise[0].tolist())}]")
        print(f"  对照：测试集最大概率平均 {p_test.max(1).values.mean().item():.4f}")

        if seed == 0:
            w1 = model[0].weight.detach()
            norms = w1.norm(dim=1)
            units = norms.topk(TOP).indices.tolist()
            print(f"  W1 范数最大的 {TOP} 个隐藏单元（从大到小）：{units}")
            print(f"    训练后范数：[{', '.join(f'{norms[u]:.4f}' for u in units)}]")
            print(f"    训练前范数：[{', '.join(f'{w1_init[u].norm():.4f}' for u in units)}]")
            print(f"    256 个单元训练后范数：最小 {norms.min():.4f}，中位数 {np.median(norms.numpy()):.4f}，最大 {norms.max():.4f}")
            for w, tag, label in ((w1, "trained", "训练后"), (w1_init, "init", "训练前")):
                imgs = w[units].reshape(TOP, 28, 28).numpy()
                np.save(os.path.join(HERE, f"w1_{tag}.npy"), imgs)
                plot_weights(imgs, units, f"种子 0，{label}的第一层权重（训练后范数最大的 8 个单元）", f"w1_{tag}.png")
                print(f"    {label}权重取值范围 [{imgs.min():.4f}, {imgs.max():.4f}]，已存 w1_{tag}.npy / w1_{tag}.png")

    print(f"\n总耗时（含数据加载与画图）{time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
