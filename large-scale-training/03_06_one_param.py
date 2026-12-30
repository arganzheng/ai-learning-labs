"""大规模训练工程（03–06）共用的小例子：同一组参数在三个框架里走一个 step。

    python 03_06_one_param.py            # 打印三个框架的每一步，并做断言

模型：A[4,3]、B[2,3]、c[5]，共 23 个元素；数据并行 2 张卡，每个 step 2 个 micro-batch。
这是单进程模拟：两张卡是 Python 里的两份张量，集合通信写成求和与拼接，不需要 GPU，也不启动 torch.distributed。
精度、次序、切点按各框架的源码：
  Megatron   DDP + DistributedOptimizer：bf16 参数常驻完整，fp32 main_grad 常驻完整，主参数与 m、v 按 buffer 区间切
  DeepSpeed  ZeRO Stage 3，bf16：每个参数拉平后按元素切，梯度归约与累加都用 bf16
  torchtitan FSDP2：每个参数按第 0 维切，fp32 参数就是主参数，前向 cast 成 bf16，梯度用 fp32 归约
梯度是直接给定的，已经除过 micro-batch 数和卡数，所以归约只剩求和。
"""
import torch

LR, B1, B2, EPS = 1e-3, 0.9, 0.95, 1e-8
ND, M = 2, 2
BF, FP = torch.bfloat16, torch.float32
SHAPES = {"A": (4, 3), "B": (2, 3), "c": (5,)}

INIT = {
    "A": [0.5, -0.25, 1.0, 0.75, -1.0, 0.25, -0.5, 1.5, -0.75, 1.25, 0.5, -1.5],
    "B": [0.25, 0.5, -0.5, -0.25, 1.0, 0.75],
    "c": [0.5, -0.5, 0.25, -0.25, 1.0],
}
# GRAD[k][r]：第 k 个 micro-batch、第 r 张卡
GRAD = [
    [{"A": [0.5, -0.25, 0.125, 0.25, 0.5, -0.125, 0.25, -0.5, 0.125, -0.25, 0.5, 0.25],
      "B": [0.25, 0.125, -0.25, 0.5, -0.125, 0.25], "c": [0.5, 0.25, -0.125, 0.25, -0.5]},
     {"A": [0.25, -0.5, 0.125, 0.125, -0.25, -0.25, 0.5, -0.25, 0.25, -0.5, 0.125, 0.5],
      "B": [0.125, 0.25, -0.5, 0.25, -0.25, 0.5], "c": [0.25, 0.125, -0.25, 0.5, -0.25]}],
    [{"A": [0.01, 0.03, 0.02, -0.02, 0.01, 0.03, 0.02, -0.01, 0.03, 0.01, -0.02, 0.02],
      "B": [0.02, 0.01, -0.03, 0.01, 0.02, -0.01], "c": [0.03, 0.02, 0.01, -0.02, 0.01]},
     {"A": [0.02, -0.02, 0.03, 0.01, 0.03, 0.01, -0.01, 0.02, 0.01, 0.03, 0.02, -0.03],
      "B": [-0.01, 0.03, 0.02, 0.02, 0.01, 0.03], "c": [0.01, -0.02, 0.03, 0.01, 0.02]}],
]


def local_grad(k, r, name):
    """反向在 bf16 里算，autograd 给出的梯度是 bf16。"""
    return torch.tensor(GRAD[k][r][name], dtype=BF)


def adam(p, g):
    """第 1 步 Adam（weight decay = 0），全部 fp32。返回新主参数、m、v。"""
    g = g.to(FP)
    m, v = (1 - B1) * g, (1 - B2) * g * g
    step = LR * (m / (1 - B1)) / ((v / (1 - B2)).sqrt() + EPS)
    return p.to(FP) - step, m, v


def megatron():
    """buffer 按反向顺序排：c、B、A，末尾补 1 个对齐到 2 的倍数；切点在第 12 个元素。"""
    order = ["c", "B", "A"]
    off, n = {}, 0
    for k in order:
        off[k] = (n, n + len(INIT[k])); n = off[k][1]
    total = (n + ND - 1) // ND * ND
    param = torch.zeros(total, dtype=BF)
    for k in order:
        param[slice(*off[k])] = torch.tensor(INIT[k], dtype=BF)
    seg = [(r * total // ND, (r + 1) * total // ND) for r in range(ND)]
    main = [param[a:b].clone().float() for a, b in seg]
    grads, hist = [torch.zeros(total, dtype=FP) for _ in range(ND)], []
    for k in range(M):
        for r in range(ND):
            for q in order:
                grads[r][slice(*off[q])] += local_grad(k, r, q)      # main_grad += param.grad
        hist.append([g.clone() for g in grads])
    red = [sum(g[a:b] for g in grads) for a, b in seg]               # reduce-scatter，fp32，每个 step 一次
    out = [adam(main[r], red[r]) for r in range(ND)]
    stale = []
    for r, (a, b) in enumerate(seg):                                 # 只写回本 rank 那一段
        q = param.clone(); q[a:b] = out[r][0].to(BF); stale.append(q)
    full = torch.cat([stale[r][a:b] for r, (a, b) in enumerate(seg)])  # 下一个 step 前向的 all-gather
    return dict(order=order, off=off, total=total, seg=seg, param=param, main=main, hist=hist, red=red,
                new=[o[0] for o in out], m=[o[1] for o in out], v=[o[2] for o in out], stale=stale, full=full)


def deepspeed():
    """每个参数各自拉平、补齐、均分；归约与累加都在 bf16 里。"""
    res = {}
    for name in SHAPES:
        p = torch.tensor(INIT[name], dtype=BF)
        n = p.numel(); s = (n + ND - 1) // ND
        pad = torch.zeros(s * ND - n, dtype=BF)
        p = torch.cat([p, pad])
        acc, hist = None, []
        for k in range(M):
            g = [torch.cat([local_grad(k, r, name), pad]) for r in range(ND)]
            red = (g[0] + g[1])                                      # reduce-scatter，bf16，每个 micro-batch 一次
            acc = red.clone() if acc is None else acc + red          # 第 1 次 copy_，之后 add_
            hist.append(dict(local=g, red=red.clone(), acc=acc.clone()))
        new, m, v = adam(p.float(), acc)
        res[name] = dict(n=n, s=s, param=p, hist=hist, grad=acc, new=new, m=m, v=v, full=new.to(BF))
    return res


def torchtitan():
    """每个参数按第 0 维切成 Shard(0)；常驻 fp32；前向、反向前 cast 成 bf16 再 all-gather。"""
    res = {}
    for name, shape in SHAPES.items():
        p = torch.tensor(INIT[name], dtype=FP)
        rows = [len(t) for t in torch.arange(shape[0]).chunk(ND)]
        w = p.numel() // shape[0]
        acc, hist = torch.zeros_like(p), []
        for k in range(M):
            g = [local_grad(k, r, name) for r in range(ND)]
            red = g[0].float() + g[1].float()                        # reduce-scatter，fp32，每个 micro-batch 一次
            acc = acc + red
            hist.append(dict(local=g, red=red.clone(), acc=acc.clone()))
        new, m, v = adam(p, acc)
        res[name] = dict(n=p.numel(), cut=rows[0] * w, param=p, hist=hist, grad=acc, new=new, m=m, v=v, full=new.to(BF))
    return res


def account():
    """按 24 个元素（23 个加 1 个对齐）算每张卡的常驻字节和一个 step 实际发出的字节。"""
    n, other = 24, 24 * (ND - 1) // ND
    resident = {"Megatron": n * 2 + n * 4 + n // ND * 12, "DeepSpeed": n // ND * 16, "torchtitan": n // ND * 16}
    sent = {"Megatron": other * 4 + other * 2,
            "DeepSpeed": M * other * (2 + 2 + 2), "torchtitan": M * other * (2 + 2 + 4)}
    return resident, sent


def check():
    mg, ds, tt = megatron(), deepspeed(), torchtitan()
    assert mg["seg"] == [(0, 12), (12, 24)] and mg["off"]["A"] == (11, 23)
    full = {k: mg["full"][slice(*mg["off"][k])] for k in SHAPES}
    main = torch.cat(mg["new"])
    for k in SHAPES:
        n = len(INIT[k]); a = main[slice(*mg["off"][k])]
        assert torch.allclose(a, ds[k]["new"][:n], atol=1e-6, rtol=0) and torch.allclose(a, tt[k]["new"], atol=1e-6, rtol=0)
        assert torch.equal(full[k], ds[k]["full"][:n]) and torch.equal(full[k], tt[k]["full"])   # 下一步前向用的 bf16 逐位相同
    assert account() == ({"Megatron": 288, "DeepSpeed": 192, "torchtitan": 192},
                         {"Megatron": 72, "DeepSpeed": 144, "torchtitan": 192})
    return mg, ds, tt


if __name__ == "__main__":
    mg, ds, tt = check()
    f = lambda t: "  ".join(f"{x:9.6f}" for x in t.tolist())
    a0 = mg["off"]["A"][0]
    print("A[0:3] 初值              ", f(tt["A"]["param"][:3]))
    print("Megatron  卡 0 main_grad ", f(mg["hist"][0][0][a0:a0 + 3]), " → ", f(mg["hist"][1][0][a0:a0 + 3]))
    print("Megatron  卡 1 main_grad ", f(mg["hist"][0][1][a0:a0 + 3]), " → ", f(mg["hist"][1][1][a0:a0 + 3]))
    print("归约后的梯度 Megatron     ", f(torch.cat(mg["red"])[a0:a0 + 3]))
    print("            DeepSpeed    ", f(ds["A"]["grad"][:3]))
    print("            torchtitan   ", f(tt["A"]["grad"][:3]))
    for nm, m, v, new in (("Megatron", *[torch.cat(mg[k])[a0:a0 + 3] for k in ("m", "v", "new")]),
                          ("DeepSpeed", *[ds["A"][k][:3] for k in ("m", "v", "new")]),
                          ("torchtitan", *[tt["A"][k][:3] for k in ("m", "v", "new")])):
        print(f"{nm:<11}m {f(m)} | v {f(v)} | 主参数 {f(new)}")
    print("下一步前向用的 bf16      ", f(tt["A"]["full"][:3]), "（三个框架逐位相同）")
    print("A 全部的新 bf16", tt["A"]["full"].tolist())
    r, s = account()
    print("每卡常驻字节", r, " 每卡每个 step 发出字节", s)
