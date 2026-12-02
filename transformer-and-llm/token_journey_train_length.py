"""token_journey_train_length.py — 文章 02 第二章第 5 节：训练的 T 小于上下文长度上限时，超出的位置会怎样。

任务：每条序列由两个随机 token a、b 交替组成（a b a b …）。位置 0 的答案 b 猜不到；
从位置 1 起，答案就是前一个位置的 token，模型要学会「看前一个位置」。
上下文长度上限都是 8，训练三个模型，再用长度 8 的新序列逐位置量 loss：
  A. 位置表 wpe 可训练，训练时每段 T = 5
  B. 位置向量是固定的正弦编码（不训练、8 个位置都有确定的值），训练时每段 T = 5
  C. 位置表 wpe 可训练，训练时每段 T = 8

运行：python token_journey_train_length.py    依赖：torch（CPU），约 1 分钟
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V, D, H, L, CTX = 16, 32, 2, 2, 8


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.c_attn, self.c_proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.c_fc, self.c_out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.register_buffer("mask", torch.tril(torch.ones(CTX, CTX)).view(1, 1, CTX, CTX))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.c_proj(y)
        return x + self.c_out(F.gelu(self.c_fc(self.ln_2(x))))


class TinyGPT(nn.Module):
    def __init__(self, learned_pos):
        super().__init__()
        self.wte = nn.Embedding(V, D)
        if learned_pos:
            self.wpe = nn.Embedding(CTX, D)                     # 可训练的位置表
        else:
            pos = torch.arange(CTX).unsqueeze(1)                # 固定的正弦位置编码，不是参数
            freq = torch.exp(-math.log(10000.0) * torch.arange(0, D, 2) / D)
            pe = torch.zeros(CTX, D)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
            self.register_buffer("pe", 0.1 * pe)
        self.learned_pos = learned_pos
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        self.lm_head = nn.Linear(D, V, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.size(1)
        p = self.wpe(torch.arange(T)) if self.learned_pos else self.pe[:T]
        x = self.wte(idx) + p
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def batch(n, T, gen):
    """n 条序列，每条 T + 1 个 token：a b a b …"""
    ab = torch.randint(0, V, (n, 2), generator=gen)
    seq = ab[:, torch.arange(T + 1) % 2]
    return seq[:, :-1], seq[:, 1:]


def run(name, learned_pos, T_train, steps=3000):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    model = TinyGPT(learned_pos)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(steps):
        x, y = batch(64, T_train, gen)
        loss = F.cross_entropy(model(x).view(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    x, y = batch(4000, CTX, torch.Generator().manual_seed(2))   # 长度 8 的新序列
    with torch.no_grad():
        per_pos = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").mean(0)
        acc = (model(x).argmax(-1) == y).float().mean(0)
    print(f"{name}")
    print("  位置      " + "  ".join(f"{i:>6d}" for i in range(CTX)))
    print("  loss      " + "  ".join(f"{v:6.3f}" for v in per_pos.tolist()))
    print("  猜对的比例 " + "  ".join(f"{v:6.3f}" for v in acc.tolist()))
    return model


print(f"词表 {V}，上下文长度上限 {CTX}；乱猜的 loss = ln {V} = {math.log(V):.3f}，位置 0 的答案本来就猜不到\n")
a = run("A. 位置表可训练，训练 T = 5", True, 5)
print("  wpe 各行的范数 " + "  ".join(f"{v:.3f}" for v in a.wpe.weight.norm(dim=1).tolist()) + "\n")
run("B. 固定正弦位置，训练 T = 5", False, 5)
print()
run("C. 位置表可训练，训练 T = 8", True, 8)
