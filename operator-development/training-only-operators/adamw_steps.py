"""《算子开发（12）：融合优化器》各张图里的数值。例子接着《带反向的算子》：RMSNorm 的 weight 和它的梯度。

依赖：torch（CPU 即可）。版本要求：在 PyTorch 2.2.2 上跑过。运行：python adamw_steps.py
"""

import copy
import struct

import torch

LR, B1, B2, EPS, WD = 0.01, 0.9, 0.95, 1e-8, 0.1
W0 = [1.0, 0.5, 1.7, 1.0]
G = [[4.58, 2.76, -1.76, 5.52], [4.0, -2.0, -2.0, 1.0], [2.0, 1.0, -1.0, 1.0]]


def show(name, v, n=6):
    print(f"  {name:<14}", [round(x, n) for x in v])


def one_step(p, g, m, v, t, verbose=True):
    """AdamW 一步，逐元素；返回新的 p、m、v。"""
    p1 = [x * (1 - LR * WD) for x in p]
    m = [B1 * a + (1 - B1) * b for a, b in zip(m, g)]
    v = [B2 * a + (1 - B2) * b * b for a, b in zip(v, g)]
    mh = [a / (1 - B1**t) for a in m]
    vh = [(a / (1 - B2**t)) ** 0.5 for a in v]
    ratio = [a / (b + EPS) for a, b in zip(mh, vh)]
    new = [a - LR * r for a, r in zip(p1, ratio)]
    if verbose:
        print(f"第 {t} 步")
        for n, x in (("g", g), ("衰减后的 p", p1), ("m", m), ("v", v), ("修正后的 m", mh), ("修正后的 √v", vh), ("比值", ratio), ("新的 p", new)):
            show(n, x)
    return new, m, v


def bf16(x):
    return torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).item()


if __name__ == "__main__":
    print("== 1. 手算两步 ==")
    p, m, v = W0, [0.0] * 4, [0.0] * 4
    for t in (1, 2):
        p, m, v = one_step(p, G[t - 1], m, v, t)
    print("== 2. 不做偏差修正，第 t 步的比值被压低多少（梯度一直不变）==")
    print("  ", {t: round((1 - B1**t) / (1 - B2**t) ** 0.5, 3) for t in (1, 2, 5, 10, 20, 50, 100)})
    print("== 3. 第 3 步：带着状态 / 状态丢了 / 只丢了步数 ==")
    a, *_ = one_step(p, G[2], m, v, 3)
    b, *_ = one_step(p, G[2], [0.0] * 4, [0.0] * 4, 1, verbose=False)
    c, *_ = one_step(p, G[2], m, v, 1, verbose=False)
    decayed = [x * (1 - LR * WD) for x in p]
    for n, x in (("带着状态", a), ("状态全丢", b), ("步数当成 1", c)):
        show(n, [i - j for i, j in zip(x, decayed)])
    print("== 4. 与 torch.optim.AdamW 核对（float64，3 步）==")
    w = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
    opt = torch.optim.AdamW([w], lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
    for g in G:
        w.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    print("  最大误差", max(abs(x - y) for x, y in zip(w.tolist(), a)))
    print("== 5. 参数顺序换了，状态对错了人 ==")
    x, y = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    opt = torch.optim.AdamW([x, y], lr=LR)
    x.grad, y.grad = torch.tensor([1.0, 1.0]), torch.tensor([-5.0, -5.0])
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    swapped = torch.optim.AdamW([y, x], lr=LR)
    swapped.load_state_dict(sd)
    print("  保存时 x 的 m", opt.state[x]["exp_avg"].tolist(), " y 的 m", opt.state[y]["exp_avg"].tolist())
    print("  读回后 x 的 m", swapped.state[x]["exp_avg"].tolist(), " y 的 m", swapped.state[y]["exp_avg"].tolist())
    print("== 6. 参数存成 bf16，小的更新加不上去 ==")
    q = 1.0
    full = 1.0
    for _ in range(4):
        q, full = bf16(q - 0.001), full - 0.001
    print("  bf16 连减 4 次 0.001:", q, " float32:", round(full, 6), " 换成 bf16:", bf16(full))
    bits = struct.unpack(">I", struct.pack(">f", 0.996))[0]
    hi = struct.unpack(">f", struct.pack(">I", bits & 0xFFFF0000))[0]
    print(f"  0.996 的 float32 位 {bits:032b}，高 16 位单独看是 {hi}")
    print("== 7. 装表：张量 5、10、3 个元素，每块 4 个元素，一次最多 4 块 ==")
    table, launches = [], []
    for ti, n in enumerate((5, 10, 3)):
        for c_ in range((n + 3) // 4):
            table.append((ti, c_))
            if len(table) == 4:
                launches.append(table)
                table = []
    launches += [table] if table else []
    for i, t in enumerate(launches):
        print(f"  第 {i} 次启动 block_to_tensor {[a for a, _ in t]} block_to_chunk {[b for _, b in t]}")
