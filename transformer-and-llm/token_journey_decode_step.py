"""token_journey_decode_step.py — 文章 02 第五、六、七章：prefill 与 decode 第 1 步穿过各方框时的形状和数字。

复用 token_journey.py 的玩具模型（同一份参数：seed 0、走过一步 AdamW），
在第 0 层的 attention 里把 Q、K、V、打分表、权重的形状和第 0 个头的权重打印出来：
  训练的前向  x (2, 5)
  prefill     prompt [3, 7, 1]
  decode 第 1 步  只送进 prefill 抽出的那 1 个 token

运行：python token_journey_decode_step.py    依赖：torch（CPU）
"""
import contextlib, io, math, os, runpy
import torch
import torch.nn.functional as F

with contextlib.redirect_stdout(io.StringIO()):          # token_journey.py 自己的输出不重复打印
    g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "token_journey.py"))
model, L = g["model"], g["L"]
attn = model.blocks[0].attn
rec = {}

def forward(x, cache=None):                               # 与 CausalSelfAttention.forward 逐行相同，只多了记录
    B, T, d = x.shape
    q, k, v = attn.c_attn(x).split(d, dim=2)
    h = attn.n_head
    q = q.view(B, T, h, d // h).transpose(1, 2)
    k = k.view(B, T, h, d // h).transpose(1, 2)
    v = v.view(B, T, h, d // h).transpose(1, 2)
    rec["q"], rec["k_new"] = tuple(q.shape), tuple(k.shape)
    rec["cache_before"] = None if cache is None or cache["k"] is None else tuple(cache["k"].shape)
    if cache is not None:
        if cache["k"] is not None:
            k = torch.cat([cache["k"], k], dim=2); v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
    S = k.size(2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
    m = attn.mask[:, :, S - T:S, :S]
    rec["scores"], rec["masked"] = tuple(att.shape), int((m == 0).sum().item())
    w = F.softmax(att.masked_fill(m == 0, float("-inf")), dim=-1)
    rec["w"] = w[0, 0]
    y = w @ v
    return attn.c_proj(y.transpose(1, 2).contiguous().view(B, T, d))
attn.forward = forward

def show(name, idx, logits):
    print(f"\n== {name}")
    print(f"  输入 {tuple(idx.shape)}；Q {rec['q']}，本次新算的 K、V {rec['k_new']}，进来时 cache 里的 K {rec['cache_before']}")
    print(f"  打分表 {rec['scores']}，其中被 mask 遮掉的格子 {rec['masked']} 个（每个头）")
    print(f"  第 0 层第 0 个头最后一行的权重 {[round(a, 3) for a in rec['w'][-1].tolist()]}")
    print(f"  logits {tuple(logits.shape)}")

def top3(logits):
    p = F.softmax(logits[0, -1], -1).topk(3)
    return "，".join(f"token {i}: {v:.4f}" for v, i in zip(p.values.tolist(), p.indices.tolist()))

with torch.no_grad():
    x = g["x"]
    lg, _ = model(x); show("训练的前向（同样的形状，不带 cache）", x, lg)
    prompt = torch.tensor([[3, 7, 1]])
    caches = [{"k": None, "v": None} for _ in range(L)]
    lg, _ = model(prompt, caches=caches, pos_offset=0); show("prefill：prompt [3, 7, 1]", prompt, lg)
    print(f"  prefill 后每层 cache 里 K 的形状 {tuple(caches[0]['k'].shape)}")
    print(f"  最后一个位置的分布里概率最高的三个：{top3(lg)}")
    nxt = lg[:, -1].argmax(-1, keepdim=True)
    lg, _ = model(nxt, caches=caches, pos_offset=3); show(f"decode 第 1 步：只送进 token {nxt.item()}，位置 3", nxt, lg)
    print(f"  这一步之后每层 cache 里 K 的形状 {tuple(caches[0]['k'].shape)}")
    print(f"  分布里概率最高的三个：{top3(lg)}")
