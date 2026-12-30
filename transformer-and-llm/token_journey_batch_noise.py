"""token_journey_batch_noise.py — 文章 02 第七章：B 取多大，一次更新的梯度就有多稳。

模型与 token_journey.py 的玩具 GPT 同样结构（V = 16、d = 8、2 层 2 头、上限 8），参数停在随机初始值。
语料是造出来的 20000 个 token：token k 后面有 70% 是 (3k + 1) mod 16，其余 30% 在 16 个里均匀随机。
每个 B 各抽 200 个 batch（T = 5），量同一个参数 wte.weight[3, 0] 的梯度，看它在 batch 之间差多少。

运行：python token_journey_batch_noise.py    依赖：torch（CPU），约 20 秒
      加参数 out.json 时，把每个 batch 的梯度写进文件（画图用）
"""
import json
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

V, D, L, H, CTX, T = 16, 8, 2, 2, 8, 5


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.c_attn, self.c_proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.c_fc, self.c_out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.register_buffer("mask", torch.tril(torch.ones(CTX, CTX)).view(1, 1, CTX, CTX))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in self.c_attn(self.ln_1(x)).split(D, dim=2))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        x = x + self.c_proj((F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D))
        return x + self.c_out(F.gelu(self.c_fc(self.ln_2(x))))


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, D), nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.size(1)))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x) @ self.wte.weight.T             # lm_head 与 wte 共用


torch.manual_seed(0)
model = TinyGPT()
gen = torch.Generator().manual_seed(0)

N = 20000
follow = torch.rand(N, generator=gen) < 0.7
rand = torch.randint(0, V, (N,), generator=gen).tolist()
data = [5]
for i in range(1, N):
    data.append((3 * data[-1] + 1) % V if follow[i] else rand[i])
windows = torch.tensor(data).unfold(0, T + 1, 1)            # 每个起点一段，T + 1 个 token


def grad(rows):
    """这些段平均出来的梯度：wte.weight 第 3 行第 0 个数。"""
    model.zero_grad(set_to_none=True)
    seg = windows[rows]
    F.cross_entropy(model(seg[:, :-1]).reshape(-1, V), seg[:, 1:].reshape(-1)).backward()
    return model.wte.weight.grad[3, 0].item()


full = grad(torch.arange(len(windows)))
print(f"整份语料（{len(windows):,} 段）的梯度: {full:+.4f}\n")
print("   B   一次更新的 token 数   200 个 batch 的平均   标准差   方向与整份语料相反的比例")
out = {"full": full, "B": {}}
for B in (1, 4, 16, 64):
    g = [grad(torch.randint(0, len(windows), (B,), generator=gen)) for _ in range(200)]
    t = torch.tensor(g)
    out["B"][B] = g
    print(f"{B:4d} {B * T:12d} {t.mean().item():+22.4f} {t.std().item():12.4f} {(t * full < 0).float().mean().item():14.1%}")
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"))
