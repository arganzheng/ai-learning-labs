"""最小的 Muon：按形状把矩阵叠成一批，一起做 Newton–Schulz；一维参数和 embedding 仍走 AdamW。

依赖：torch（CPU 即可）。装的版本有 torch.optim.Muon（2.9 起）时，顺带和它比一次。
运行：python muon_optimizer.py    # 随机数固定了种子 0

对应文章：《算子开发（12）：融合优化器》第十一章。
"""

from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

COEF = (3.4445, -4.7750, 2.0315)


def newton_schulz_batch(x, steps=5, eps=1e-7):
    """x：[批, 行, 列]，每个矩阵各自正交化。"""
    a, b, c = COEF
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    for _ in range(steps):
        gram = x @ x.mT
        gram = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)      # b·gram + c·gram²
        x = torch.baddbmm(x, gram, x, beta=a)                        # a·x + gram·x
    return x.mT if tall else x


class MyMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, steps=5, batched=True):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      steps=steps, batched=batched))
        for p in (p for g in self.param_groups for p in g["params"]):
            if p.ndim != 2:
                raise ValueError(f"Muon 只收二维参数，收到 {tuple(p.shape)}")
        self.calls = 0                                               # 调了几次 newton_schulz_batch

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            buckets = defaultdict(list)                              # 形状 -> [(参数, 待正交化的矩阵)]
            mom = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - mom)
                key = p.shape if group["batched"] else id(p)
                buckets[key].append((p, p.grad.lerp(buf, mom)))      # Nesterov
            for items in buckets.values():
                out = newton_schulz_batch(torch.stack([u for _, u in items]), group["steps"])
                self.calls += 1
                for (p, _), u in zip(items, out):
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(u, alpha=-group["lr"] * scale)


def split_params(model):
    """隐藏层的二维权重给 Muon；embedding、输出层、归一化和偏置给 AdamW。"""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        hidden = p.ndim == 2 and not name.startswith(("emb.", "head."))
        (muon if hidden else adamw).append((name, p))
    return muon, adamw


class Net(nn.Module):
    def __init__(self, dim=16, layers=3):
        super().__init__()
        self.emb = nn.Embedding(32, dim)
        self.layers = nn.ModuleList(
            nn.ModuleDict(dict(norm=nn.LayerNorm(dim), w1=nn.Linear(dim, 2 * dim, bias=False),
                               w2=nn.Linear(2 * dim, dim, bias=False))) for _ in range(layers))
        self.head = nn.Linear(dim, 32, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        for l in self.layers:
            x = x + l["w2"](F.silu(l["w1"](l["norm"](x))))
        return self.head(x)


def train(make_muon, steps=10):
    torch.manual_seed(0)
    model = Net().double()
    ids, target = torch.randint(0, 32, (4, 8)), torch.randint(0, 32, (4, 8))
    muon, adamw = split_params(model)
    opts = [make_muon([p for _, p in muon]), torch.optim.AdamW([p for _, p in adamw], lr=1e-2)]
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(model(ids).flatten(0, 1), target.flatten())
        losses.append(loss.item())
        for o in opts:
            o.zero_grad()
        loss.backward()
        for o in opts:
            o.step()
    return losses, [p.detach() for p in model.parameters()], opts, (muon, adamw)


def diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def main():
    losses, params, opts, (muon, adamw) = train(lambda ps: MyMuon(ps, lr=2e-2))
    print("== 1. 参数怎样分 ==")
    print("Muon ：", [f"{n} {tuple(p.shape)}" for n, p in muon])
    print("AdamW：", [n for n, _ in adamw])
    print("== 2. 同形状叠成一批 ==")
    _, one, opts1, _ = train(lambda ps: MyMuon(ps, lr=2e-2, batched=False))
    print(f"10 步里 Newton–Schulz 启动：逐个 {opts1[0].calls} 次，按形状成批 {opts[0].calls} 次")
    print(f"两种做法的参数最大差 {diff(params, one):.1e}")
    print("== 3. 训练 10 步 ==")
    print("损失", [round(v, 3) for v in losses])
    print("Muon 的状态：", list(opts[0].state_dict()["state"][0]))
    print("== 4. 和 torch.optim.Muon 比 ==")
    if hasattr(torch.optim, "Muon"):
        _, ref, _, _ = train(lambda ps: torch.optim.Muon(ps, lr=2e-2))
        print(f"参数最大差 {diff(params, ref):.1e}（它在 bf16 上迭代，这里是 float64）")
    else:
        print(f"PyTorch {torch.__version__} 没有 torch.optim.Muon，跳过")


if __name__ == "__main__":
    main()
