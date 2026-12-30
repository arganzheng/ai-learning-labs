"""inside_gpt2.py — 打开训好的 GPT-2 small，看每一层在做什么（只做推理）。

    python inside_gpt2.py check       # 先确认工具没有写错（不带参数时也运行它）
    python inside_gpt2.py heads       # 144 个头各在看什么
    python inside_gpt2.py lens        # 每一层之后，模型会猜什么（logit lens）
    python inside_gpt2.py contrib     # 一个答案是哪些部件加出来的
    python inside_gpt2.py induction   # 照抄前文
    python inside_gpt2.py compose     # 照抄的头是不是靠「看前一个 token」的头
    python inside_gpt2.py ablate      # 关掉一个部件，loss 变多少（最慢）
    python inside_gpt2.py fact        # 事实知识经过哪条路
    python inside_gpt2.py fact_bos    # 同上，句首加 <|endoftext|>，主语不再占第 0 个位置
    python inside_gpt2.py fact_ctrl   # fact_bos 的对照：切断最后一个 token 与主语之外的 token；逐层切断

层和头从 0 编号（L4H11 = 第 4 层第 11 头）。终端输出见 expected/inside_gpt2_*.txt，画图用的数写到 out/inside_gpt2_*.json。
依赖：torch、transformers、datasets。第一次运行从 Hugging Face 下载 GPT-2 small 和 WikiText-2。
"""
import json
import os
import sys
from contextlib import contextmanager

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
import torch.nn as nn
from torch.nn import functional as F
from datasets import disable_progress_bars, load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from nanogpt_model import GPT

HERE = os.path.dirname(os.path.abspath(__file__))
N_LAYER, N_HEAD, D_HEAD = 12, 12, 64
N_SEG, SEG_LEN, BATCH = 50, 256, 10
SEED = 0
# 评测文本：WikiText-2 raw 的验证集，固定到这个版本
DATA_REPO, DATA_CONFIG = "Salesforce/wikitext", "wikitext-2-raw-v1"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"

torch.manual_seed(SEED)
torch.set_grad_enabled(False)
tok = GPT2TokenizerFast.from_pretrained("gpt2")


# ---------------------------------------------------------------- 模型与数据
def load_model():
    model = GPT.from_pretrained("gpt2").eval().float()
    for block in model.transformer.h:
        # 改走手写 attention：这条路径里才有 attention 权重，它用名为 bias 的下三角 mask
        block.attn.flash = False
        block.attn.register_buffer("bias", torch.tril(torch.ones(1024, 1024)).view(1, 1, 1024, 1024))
        # GPT-2 原版的 FFN 用 tanh 近似的 GELU；nanogpt_model.py 写的是精确版，这里换回来
        block.mlp.gelu = nn.GELU(approximate="tanh")
    return model


def wikitext():
    """返回两组各 50 段、每段 256 个 token：评测用，以及算平均值用（紧接着的另外 50 段）。"""
    disable_progress_bars()
    ds = load_dataset(DATA_REPO, DATA_CONFIG, split="validation", revision=DATA_REVISION)
    ids = tok("".join(ds["text"]), verbose=False)["input_ids"]
    n = N_SEG * SEG_LEN
    cut = lambda a: torch.tensor(ids[a:a + n]).view(N_SEG, SEG_LEN)
    return cut(0), cut(n)


def encode(text):
    return torch.tensor([tok(text)["input_ids"]])


def names(ids):
    return [tok.decode([int(i)]) for i in ids]


def save_json(cmd, obj):
    with open(os.path.join(HERE, "out", f"inside_gpt2_{cmd}.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print(f"\n画图数据已存 out/inside_gpt2_{cmd}.json")


# ---------------------------------------------------------------- hook 工具
@contextmanager
def hooked(handles):
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def capture(model, idx):
    """前向一次，记下每一层的 attention 权重、每一站的残差流、每个子层的输出。"""
    c = {"att": [None] * N_LAYER, "resid": [None] * (N_LAYER + 1),
         "attn_out": [None] * N_LAYER, "mlp_out": [None] * N_LAYER, "head_in": [None] * N_LAYER}
    hs = []
    for l, block in enumerate(model.transformer.h):
        def block_in(mod, args, l=l):
            c["resid"][l] = args[0]                       # 第 l 站

        def attn_in(mod, args, l=l):
            x = args[0]
            B, T, C = x.shape
            q, k, _ = mod.c_attn(x).split(C, dim=2)       # 和 nanogpt_model.py 里的算法一样
            q = q.view(B, T, N_HEAD, D_HEAD).transpose(1, 2)
            k = k.view(B, T, N_HEAD, D_HEAD).transpose(1, 2)
            score = (q @ k.transpose(-2, -1)) / D_HEAD ** 0.5
            score = score.masked_fill(mod.bias[:, :, :T, :T] == 0, float("-inf"))
            c["att"][l] = F.softmax(score, dim=-1)        # (B, 头, T, T)

        def proj_in(mod, args, l=l):
            c["head_in"][l] = args[0]                     # 12 个头的输出拼在一起

        def attn_out(mod, args, out, l=l):
            c["attn_out"][l] = out

        def mlp_out(mod, args, out, l=l):
            c["mlp_out"][l] = out

        hs += [block.register_forward_pre_hook(block_in), block.attn.register_forward_pre_hook(attn_in),
               block.attn.c_proj.register_forward_pre_hook(proj_in),
               block.attn.register_forward_hook(attn_out), block.mlp.register_forward_hook(mlp_out)]

    def last(mod, args):
        c["resid"][N_LAYER] = args[0]                     # 第 12 站

    hs.append(model.transformer.ln_f.register_forward_pre_hook(last))
    with hooked(hs):
        c["logits"] = model(idx, targets=idx)[0]          # 传 targets 才会算每个位置的 logits
    return c


def part_hooks(model, parts, mean=None):
    """关掉 parts 里的部件。mean=None 表示置零，否则换成 mean 里按位置的平均输出。
    部件写成 ("pos",)、("attn", 层)、("mlp", 层)、("head", 层, 头)。"""
    hs = []
    for part in parts:
        kind = part[0]
        if kind == "head":
            _, l, h = part
            cols = slice(h * D_HEAD, (h + 1) * D_HEAD)

            def head(mod, args, l=l, cols=cols):
                y = args[0].clone()
                y[..., cols] = 0 if mean is None else mean["head_in"][l][:y.shape[1], cols]
                return (y,)

            hs.append(model.transformer.h[l].attn.c_proj.register_forward_pre_hook(head))
            continue
        if kind == "pos":
            module, key = model.transformer.wpe, lambda T: mean["pos"][:T]
        else:
            l = part[1]
            module = getattr(model.transformer.h[l], kind)
            key = lambda T, kind=kind, l=l: mean[kind + "_out"][l][:T]

        def whole(mod, args, out, key=key):
            if mean is None:
                return torch.zeros_like(out)
            T = out.shape[-2]
            return key(T).expand_as(out)

        hs.append(module.register_forward_hook(whole))
    return hs


def mean_outputs(model, data):
    """每个部件在 data 上按位置平均的输出。"""
    total = {}
    for batch in data.split(BATCH):
        c = capture(model, batch)
        for key in ("attn_out", "mlp_out", "head_in"):
            s = [t.sum(0) for t in c[key]]
            total[key] = s if key not in total else [a + b for a, b in zip(total[key], s)]
    mean = {key: [t / len(data) for t in v] for key, v in total.items()}
    mean["pos"] = model.transformer.wpe(torch.arange(data.shape[1]))  # 位置表与文本无关
    return mean


def losses(model, data):
    """每条序列每个位置预测下一个 token 的 loss，形状 (条数, 长度 - 1)。"""
    out = []
    for batch in data.split(BATCH):
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        logits = model(x, targets=y)[0]
        out.append(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y))
    return torch.cat(out)


@contextmanager
def cut(model, layers, pairs):
    """在 layers 这几层里，让 pairs 里的 (查询位置, 被看位置) 打分变成 -inf（把 mask 那一格改成 0）。"""
    old = {l: model.transformer.h[l].attn.bias for l in layers}
    try:
        for l in layers:
            m = old[l].clone()
            for q, k in pairs:
                m[0, 0, q, k] = 0
            model.transformer.h[l].attn.bias = m
        yield
    finally:
        for l in layers:
            model.transformer.h[l].attn.bias = old[l]


def rank_of(logits, i):
    return int((logits > logits[i]).sum()) + 1


def print_grid(title, grid, fmt="{:6.3f}"):
    print(f"\n{title}（行 = 层，列 = 头）")
    print("      " + "".join(f"{h:>7d}" for h in range(N_HEAD)))
    for l in range(N_LAYER):
        print(f"  L{l:<3d}" + "".join(f"{fmt.format(float(grid[l][h])):>7s}" for h in range(N_HEAD)))


def top_heads(grid, k=5):
    v, i = grid.flatten().topk(k)
    return [(int(n) // N_HEAD, int(n) % N_HEAD, float(x)) for x, n in zip(v, i)]


def fmt_heads(heads):
    return "  ".join(f"L{l}H{h} {v:.3f}" for l, h, v in heads)


def print_matrix(att, tokens):
    labels = [repr(t)[1:-1].replace(" ", "␣") for t in tokens]
    print(" " * 14 + "".join(f"{s[:8]:>9s}" for s in labels))
    for i, s in enumerate(labels):
        print(f"  {s[:12]:12s}" + "".join(f"{att[i, j]:9.3f}" for j in range(len(labels))))


# ---------------------------------------------------------------- 0. check
def check(model):
    data, _ = wikitext()
    hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    print("== 1. 手写 attention 路径 vs Hugging Face GPT-2")
    worst_logit = worst_att = 0.0
    for name, idx in [("The cat sat …", encode("The cat sat on the mat because it was tired")),
                      ("评测文本第 0 段", data[:1]), ("评测文本第 1 段", data[1:2])]:
        c = capture(model, idx)
        ref = hf(idx, output_attentions=True)
        d_logit = (c["logits"] - ref.logits).abs().max().item()
        d_att = max((a - b).abs().max().item() for a, b in zip(c["att"], ref.attentions))
        worst_logit, worst_att = max(worst_logit, d_logit), max(worst_att, d_att)
        print(f"  {name}：logits 最大差 {d_logit:.2e}（logits 最大绝对值 {ref.logits.abs().max():.0f}），attention 权重最大差 {d_att:.2e}")

    print("\n== 2. 套上 hook、什么都不关时的 loss vs 原模型")
    base = losses(model, data[:BATCH]).mean().item()
    mean = mean_outputs(model, data[:BATCH])
    hs = []
    for block in model.transformer.h:   # 和关部件时挂在同样的位置，但原样传回
        hs.append(block.attn.c_proj.register_forward_pre_hook(lambda m, a: (a[0].clone(),)))
        hs += [block.attn.register_forward_hook(lambda m, a, o: o.clone()),
               block.mlp.register_forward_hook(lambda m, a, o: o.clone())]
    hs.append(model.transformer.wpe.register_forward_hook(lambda m, a, o: o.clone()))
    with hooked(hs), cut(model, range(N_LAYER), []):
        same = losses(model, data[:BATCH]).mean().item()
    with hooked(part_hooks(model, [("head", 0, 1)], mean)):
        other = losses(model, data[:BATCH]).mean().item()
    print(f"  原模型 {base:.6f}，套 hook {same:.6f}，差 {abs(base - same):.2e}")
    print(f"  （对照：关掉 L0H1 时是 {other:.6f}，说明 hook 确实改得动结果）")

    print("\n== 3. 各部件贡献之和 = 最后的 logit")
    worst_sum = 0.0
    for text, right, wrong in CONTRIB:
        r = contributions(model, text, right, wrong)
        for w in (0, 1):
            err = abs(r["sum"][w] - r["logit"][w])
            worst_sum = max(worst_sum, err)
            print(f"  {text!r} → {(right, wrong)[w]!r}：27 项之和 {r['sum'][w]:.5f}，实际 logit {r['logit'][w]:.5f}，差 {err:.2e}")

    ok = [worst_logit < 1e-3 and worst_att < 1e-4, abs(base - same) < 1e-6, worst_sum < 1e-3]
    print("\n结果：" + "，".join(f"第 {i + 1} 项{'通过' if v else '不通过'}" for i, v in enumerate(ok)))
    save_json("check", {"max_logit_diff": worst_logit, "max_attention_diff": worst_att,
                        "loss": base, "loss_hooked": same, "max_contrib_error": worst_sum})
    if not all(ok):
        sys.exit(1)


# ---------------------------------------------------------------- 1. heads
def heads(model):
    text = "The cat sat on the mat because it was tired"
    idx = encode(text)
    att = capture(model, idx)["att"]
    out = {"sentence": text, "tokens": names(idx[0])}
    for l, h in [(4, 11), (4, 3)]:
        print(f"\n== L{l}H{h} 在 {text!r} 上的权重（每行是一个查询位置，和为 1）")
        print_matrix(att[l][0, h], names(idx[0]))
        out[f"L{l}H{h}"] = att[l][0, h].tolist()

    # 50 段评测文本上的四个平均值，查询位置从 1 开始
    data, _ = wikitext()
    T = SEG_LEN
    keys = {"prev": "看前一个 token", "first": "看第 0 个 token", "self": "看自己", "dup": "看前面出现过的同一个 token"}
    total = {k: torch.zeros(N_LAYER, N_HEAD, dtype=torch.float64) for k in keys}
    n_query, n_dup = 0, 0
    for batch in data.split(BATCH):
        att = capture(model, batch)["att"]
        same = (batch[:, :, None] == batch[:, None, :]) & torch.ones(T, T).tril(-1).bool()  # (B, q, k)：k < q 且同一个 token
        has = same.any(-1)                                   # 这个查询位置的 token 前面出现过
        has[:, 0] = False
        n_query += len(batch) * (T - 1)
        n_dup += int(has.sum())
        for l in range(N_LAYER):
            a = att[l]                                       # (B, 头, q, k)
            total["prev"][l] += a.diagonal(-1, 2, 3).sum((0, 2))
            total["first"][l] += a[:, :, 1:, 0].sum((0, 2))
            total["self"][l] += a.diagonal(0, 2, 3)[:, :, 1:].sum((0, 2))
            total["dup"][l] += (a * same[:, None]).sum(-1).transpose(1, 2)[has].sum(0)
    grids = {k: total[k] / (n_dup if k == "dup" else n_query) for k in keys}
    print(f"\n== 50 段评测文本：{n_query} 个查询位置，其中 {n_dup} 个的 token 前面出现过（「同一个 token」只在这些位置上平均）")
    for k, title in keys.items():
        print_grid(title, grids[k])
    print("\n== 每一类的前 5 名")
    for k, title in keys.items():
        print(f"  {title}：{fmt_heads(top_heads(grids[k]))}")
    print("\n== 主要在看第 0 个 token 的头有多少（144 个里，平均权重超过阈值）")
    for th in (0.3, 0.5, 0.7, 0.9):
        print(f"  > {th}：{int((grids['first'] > th).sum())} 个")
    print("  按层数 > 0.5 的头：" + " ".join(f"L{l}:{int((grids['first'][l] > 0.5).sum())}" for l in range(N_LAYER)))
    out.update({k: grids[k].tolist() for k in keys})
    save_json("heads", out)


# ---------------------------------------------------------------- 2. lens
def lens_logits(model, resid):
    return model.lm_head(model.transformer.ln_f(resid))


def lens(model):
    out = {"examples": [], "average": []}
    for text in ["The Eiffel Tower is located in the city of", "Michael Jordan plays the sport of",
                 "The cat sat on the", "1, 2, 3, 4,"]:
        idx = encode(text)
        resid = capture(model, idx)["resid"]
        final = int(lens_logits(model, resid[N_LAYER][0, -1]).argmax())
        print(f"\n== {text!r}　最终答案 {tok.decode([final])!r}")
        stations = []
        for s in range(N_LAYER + 1):
            logits = lens_logits(model, resid[s][0, -1])
            p, i = F.softmax(logits, -1).topk(5)
            top = [[t, v] for t, v in zip(names(i), p.tolist())]
            rank, prob = rank_of(logits, final), F.softmax(logits, -1)[final].item()
            stations.append({"station": s, "top5": top, "final_rank": rank, "final_prob": prob})
            print(f"  第 {s:2d} 站　答案名次 {rank:5d}（概率 {prob:.4f}）　前 5：" + "  ".join(f"{t!r} {v:.3f}" for t, v in top))
        out["examples"].append({"text": text, "answer": tok.decode([final]), "stations": stations})

    data, _ = wikitext()
    loss = torch.zeros(N_LAYER + 1, dtype=torch.float64)
    agree = torch.zeros(N_LAYER + 1, dtype=torch.float64)
    for batch in data.split(BATCH):
        resid = capture(model, batch)["resid"]
        final = lens_logits(model, resid[N_LAYER]).argmax(-1)
        for s in range(N_LAYER + 1):
            logits = lens_logits(model, resid[s])
            loss[s] += F.cross_entropy(logits[:, :-1].flatten(0, 1), batch[:, 1:].flatten(), reduction="sum")
            agree[s] += (logits.argmax(-1) == final).sum()
    loss /= data[:, 1:].numel()
    agree /= data.numel()
    print("\n== 50 段评测文本的平均")
    print("  站　平均 loss　第一名与最终第一名相同的比例")
    for s in range(N_LAYER + 1):
        print(f"  {s:2d}　{loss[s]:9.4f}　{agree[s]:.4f}")
        out["average"].append({"station": s, "loss": loss[s].item(), "agree": agree[s].item()})
    save_json("lens", out)


# ---------------------------------------------------------------- 3. contrib
CONTRIB = [("The Eiffel Tower is located in the city of", " Paris", " London"),
           ("Michael Jordan plays the sport of", " basketball", " football")]


def contributions(model, text, right, wrong):
    """最后一个位置上，每个部件给 right / wrong 两个词各加了多少分。"""
    ids = [tok(w)["input_ids"] for w in (right, wrong)]
    assert all(len(i) == 1 for i in ids), "两个词都必须是单个 token"
    ids = [i[0] for i in ids]
    idx = encode(text)
    T = idx.shape[1]
    c = capture(model, idx)
    ln = model.transformer.ln_f
    x = c["resid"][N_LAYER][0, -1]
    scale = ln.weight / torch.sqrt(x.var(unbiased=False) + 1e-5)   # 缩放固定成这次实际运行的值
    W = model.lm_head.weight[ids]                                  # (2, 768)

    def score(v):                                                  # 固定缩放后，打分对 v 是线性的
        return (W @ (scale * (v - v.mean()))).tolist()

    parts = [("token embedding", model.transformer.wte(idx)[0, -1]), ("位置向量", model.transformer.wpe.weight[T - 1])]
    for l in range(N_LAYER):
        parts.append((f"attention L{l}", c["attn_out"][l][0, -1]))
        parts.append((f"FFN L{l}", c["mlp_out"][l][0, -1]))
    items = [(name, score(v)) for name, v in parts]
    items.append(("LayerNorm 偏置", (W @ ln.bias).tolist()))
    total = [sum(s[w] for _, s in items) for w in (0, 1)]
    return {"items": items, "sum": total, "logit": (model.lm_head(ln(x))[ids]).tolist(),
            "cache": c, "score": score, "tokens": names(idx[0]), "ids": ids}


def contrib(model):
    out = []
    for text, right, wrong in CONTRIB:
        r = contributions(model, text, right, wrong)
        final = model.lm_head(model.transformer.ln_f(r["cache"]["resid"][N_LAYER][0, -1]))
        p = F.softmax(final, -1)
        print(f"\n======== {text!r}：分数差 = {right!r} − {wrong!r}")
        print(f"  模型给 {right!r} 概率 {p[r['ids'][0]]:.4f}（第 {rank_of(final, r['ids'][0])} 名），"
              f"{wrong!r} 概率 {p[r['ids'][1]]:.4f}（第 {rank_of(final, r['ids'][1])} 名）")
        print(f"  {'部件':16s}{right:>12s}{wrong:>12s}{'差':>10s}")
        for name, (a, b) in r["items"]:
            print(f"  {name:16s}{a:12.3f}{b:12.3f}{a - b:10.3f}")
        d = r["sum"][0] - r["sum"][1]
        print(f"  {'27 项之和':16s}{r['sum'][0]:12.3f}{r['sum'][1]:12.3f}{d:10.3f}")
        print(f"  {'实际 logit':16s}{r['logit'][0]:12.3f}{r['logit'][1]:12.3f}{r['logit'][0] - r['logit'][1]:10.3f}")

        # 分数差最大的那个 attention 层，拆成 12 个头
        diff = {name: a - b for name, (a, b) in r["items"]}
        best = max(range(N_LAYER), key=lambda l: diff[f"attention L{l}"])
        attn, c = model.transformer.h[best].attn, r["cache"]
        y = c["head_in"][best][0, -1]
        head_diff = []
        for h in range(N_HEAD):
            cols = slice(h * D_HEAD, (h + 1) * D_HEAD)
            a, b = r["score"](attn.c_proj.weight[:, cols] @ y[cols])
            head_diff.append(a - b)
        a, b = r["score"](attn.c_proj.bias)
        print(f"\n  贡献最大的 attention 层是 L{best}（{diff[f'attention L{best}']:.3f}），拆成 12 个头：")
        print("   " + "".join(f"  H{h}:{v:.3f}" for h, v in enumerate(head_diff)))
        print(f"    输出投影的偏置 {a - b:.3f}；12 个头 + 偏置 = {sum(head_diff) + a - b:.3f}")
        h = max(range(N_HEAD), key=lambda i: head_diff[i])
        row = c["att"][best][0, h, -1]
        print(f"  最大的头 L{best}H{h}（{head_diff[h]:.3f}）在最后一个位置看的是：" +
              "  ".join(f"{t!r} {v:.3f}" for t, v in zip(r["tokens"], row.tolist())))
        out.append({"text": text, "right": right, "wrong": wrong,
                    "items": [{"name": n, "right": a, "wrong": b, "diff": a - b} for n, (a, b) in r["items"]],
                    "sum": r["sum"], "logit": r["logit"], "top_layer": best, "head_diff": head_diff,
                    "proj_bias_diff": a - b, "top_head": h, "tokens": r["tokens"], "top_head_attention": row.tolist()})
    save_json("contrib", out)


# ---------------------------------------------------------------- 4. induction
def repeated(n_seq, length, generator):
    """<|endoftext|> + 一段互不相同的随机 token + 原样再来一遍。"""
    rows = []
    for _ in range(n_seq):
        part = torch.randperm(tok.eos_token_id, generator=generator)[:length]
        rows.append(torch.cat([torch.tensor([tok.eos_token_id]), part, part]))
    return torch.stack(rows)


def induction_data():
    return repeated(100, 50, torch.Generator().manual_seed(SEED))


def induction_scores(model, data):
    """induction 分数与前一个 token 分数，都是 12 × 12。"""
    n = (data.shape[1] - 1) // 2
    # 第二遍的查询位置 q：同一个 token 上次在 q - n，它后面那个在 q - n + 1。最后一个位置没有下一个词，不算
    q = torch.arange(n + 1, 2 * n)
    ind = torch.zeros(N_LAYER, N_HEAD, dtype=torch.float64)
    prev = torch.zeros(N_LAYER, N_HEAD, dtype=torch.float64)
    for batch in data.split(BATCH):
        att = capture(model, batch)["att"]
        for l in range(N_LAYER):
            ind[l] += att[l][:, :, q, q - n + 1].sum((0, 2))
            prev[l] += att[l].diagonal(-1, 2, 3).sum((0, 2))
    return ind / (len(data) * len(q)), prev / (len(data) * (data.shape[1] - 1))


def induction(model):
    data = induction_data()
    loss = losses(model, data).mean(0)                  # loss[i] 是预测第 i + 1 个位置的 loss
    first, second = loss[:50], loss[50:]
    print(f"100 条序列，长度 {data.shape[1]}：<|endoftext|> + 50 个 token + 同样的 50 个 token（种子 {SEED}）")
    print(f"\n== loss：第一遍平均 {first.mean():.4f}，第二遍平均 {second.mean():.4f}"
          f"（第二遍去掉第一个 token 后 {second[1:].mean():.4f}）")
    print("  位置（被预测的 token）　loss")
    for i, v in enumerate(loss.tolist()):
        print(f"  {i + 1:3d}　{'第一遍' if i < 50 else '第二遍'}　{v:8.4f}")

    ind, prev = induction_scores(model, data)
    print_grid("第二遍的位置上，看「上一次出现之后的那个 token」的平均权重", ind)
    print(f"  前 5 名：{fmt_heads(top_heads(ind))}")
    print_grid("同样的序列上，看前一个 token 的平均权重", prev)
    print(f"  前 5 名：{fmt_heads(top_heads(prev))}")

    l, h, v = top_heads(ind, 1)[0]
    small = repeated(1, 4, torch.Generator().manual_seed(SEED))
    att = capture(model, small)["att"][l][0, h]
    print(f"\n== 小例子：L{l}H{h} 的整张权重表，序列是 <|endoftext|> + 4 个 token 重复一遍")
    print_matrix(att, names(small[0]))
    save_json("induction", {"loss": loss.tolist(), "induction_score": ind.tolist(), "prev_score": prev.tolist(),
                            "top_induction": top_heads(ind), "top_prev": top_heads(prev),
                            "small": {"head": [l, h], "tokens": names(small[0]), "attention": att.tolist()}})


# ---------------------------------------------------------------- 4b. compose
def compose(model):
    """induction 头要先知道「每个位置的前一个 token 是谁」，这条信息应该由更前面的层里看前一个 token 的头写进来。
    检验：关掉一个头（换平均），看 5 个 induction 头还能不能找对位置。"""
    data = induction_data()
    _, other = wikitext()
    mean = mean_outputs(model, other)
    ind, prev = induction_scores(model, data)
    top = [(l, h) for l, h, _ in top_heads(ind)]
    prev_heads = [(l, h) for l, h, _ in top_heads(prev)]
    first = min(l for l, _ in top)
    others = [(l, h) for l in range(first) for h in range(N_HEAD) if (l, h) not in prev_heads]
    g = torch.Generator().manual_seed(SEED)
    control = [others[i] for i in torch.randperm(len(others), generator=g)[:5].tolist()]
    print("关掉的头（换平均）　　" + "".join(f"{f'L{l}H{h}':>8s}" for l, h in top) + "　第二遍 loss")
    out = {"induction_heads": top, "rows": []}

    def row(name, group):
        with hooked(part_hooks(model, [("head", l, h) for l, h in group], mean)):
            score, _ = induction_scores(model, data)
            loss = losses(model, data)[:, 50:].mean().item()
        v = [score[l, h].item() for l, h in top]
        out["rows"].append({"name": name, "heads": group, "scores": v, "second_pass": loss})
        print(f"  {name:20s}" + "".join(f"{x:8.3f}" for x in v) + f"{loss:10.4f}", flush=True)

    row("都不关", [])
    for l, h in prev_heads:
        row(f"看前一个 token：L{l}H{h}", [(l, h)])
    for l, h in control:
        row(f"随机对照：L{l}H{h}", [(l, h)])
    small = repeated(1, 4, torch.Generator().manual_seed(SEED))
    l, h = prev_heads[0]
    att = capture(model, small)["att"][l][0, h]
    print(f"\n== 小例子：L{l}H{h} 的整张权重表，序列与 induction 的小例子相同")
    print_matrix(att, names(small[0]))
    out["small"] = {"head": [l, h], "tokens": names(small[0]), "attention": att.tolist()}
    save_json("compose", out)


# ---------------------------------------------------------------- 5. ablate
def ablate(model):
    data, other = wikitext()
    seqs = induction_data()
    mean = mean_outputs(model, other)
    base = losses(model, data).mean().item()
    base2 = losses(model, seqs)[:, 50:].mean().item()
    print(f"基准（什么都不关）：评测文本 loss {base:.4f}；重复序列第二遍 loss {base2:.4f}")
    print("平均值来自评测文本之后的另外 50 段。下面每个数是关掉之后的 loss，括号里是比基准多出多少。")
    out = {"base": base, "base_second_pass": base2}

    def run(parts, inputs=data, first_col=0):
        res = {}
        for mode, m in (("zero", None), ("mean", mean)):
            with hooked(part_hooks(model, parts, m)):
                res[mode] = losses(model, inputs)[:, first_col:].mean().item()
        return res

    def line(name, res, ref=base):
        print(f"  {name:28s}置零 {res['zero']:8.4f}（{res['zero'] - ref:+8.4f}）　"
              f"换平均 {res['mean']:8.4f}（{res['mean'] - ref:+8.4f}）", flush=True)

    print("\n== 位置表")
    out["pos"] = run([("pos",)])
    line("整张位置表", out["pos"])
    # 位置表的输出与文本无关，「按文本平均」换回的就是它自己。补做一种：所有位置都换成同一个平均向量
    wpe = model.transformer.wpe
    avg = wpe.weight[:SEG_LEN - 1].mean(0)
    with hooked([wpe.register_forward_hook(lambda m, a, o: avg.expand_as(o))]):
        out["pos_averaged_over_positions"] = losses(model, data).mean().item()
    v = out["pos_averaged_over_positions"]
    print(f"  补充：每个位置都换成前 255 行位置向量的平均 {v:8.4f}（{v - base:+8.4f}）")

    print("\n== 整类")
    for kind, name in (("attn", "全部 attention"), ("mlp", "全部 FFN")):
        out["all_" + kind] = run([(kind, l) for l in range(N_LAYER)])
        line(name, out["all_" + kind])

    print("\n== 单层")
    for kind, name in (("attn", "attention"), ("mlp", "FFN")):
        out["layer_" + kind] = [run([(kind, l)]) for l in range(N_LAYER)]
        for l, res in enumerate(out["layer_" + kind]):
            line(f"{name} L{l}", res)

    print("\n== 单头（144 个，各关一次）")
    single = [[run([("head", l, h)]) for h in range(N_HEAD)] for l in range(N_LAYER)]
    for mode, title in (("zero", "置零"), ("mean", "换平均")):
        grid = torch.tensor([[single[l][h][mode] - base for h in range(N_HEAD)] for l in range(N_LAYER)])
        out["head_" + mode] = grid.tolist()
        print_grid(f"{title}：loss 增加量", grid)
        print(f"  增加最多的 5 个：{fmt_heads(top_heads(grid))}")
        print(f"  增加超过 0.01 的头 {int((grid > 0.01).sum())} 个；loss 反而下降的头 {int((grid < 0).sum())} 个")

    print("\n== 一组头：实验 4 的前 5 个 induction 头 vs 随机 5 个其他头")
    ind, _ = induction_scores(model, seqs)
    top = [(l, h) for l, h, _ in top_heads(ind)]
    others = [(l, h) for l in range(N_LAYER) for h in range(N_HEAD) if (l, h) not in top]
    g = torch.Generator().manual_seed(SEED)
    groups = [("induction 头", top)]
    for n in range(5):
        groups.append((f"随机对照 {n + 1}", [others[i] for i in torch.randperm(len(others), generator=g)[:5].tolist()]))
    out["groups"] = []
    for name, group in groups:
        parts = [("head", l, h) for l, h in group]
        text, second = run(parts), run(parts, seqs, 50)
        print(f"\n  {name}：" + " ".join(f"L{l}H{h}" for l, h in group))
        line("评测文本", text)
        line("重复序列第二遍", second, base2)
        out["groups"].append({"name": name, "heads": group, "text": text, "second_pass": second})

    print("\n== 结构改动")

    def report(name):
        x = losses(model, data)
        v = x.mean().item()
        note = "" if torch.isfinite(x).all() else "　出现了 nan / inf"
        print(f"  {name}：loss {v:.4f}（{v - base:+.4f}）{note}")
        return v if not note else str(v)          # JSON 里没有 nan / inf，存成字符串

    blocks = model.transformer.h
    for b in blocks:   # 每个子层只输出自己的结果，不加回输入
        b.forward = lambda x, b=b: b.mlp(b.ln_2(b.attn(b.ln_1(x))))
    out["no_residual"] = report("去掉所有残差相加")
    for b in blocks:
        del b.forward

    norms = [(b, n) for b in blocks for n in ("ln_1", "ln_2")] + [(model.transformer, "ln_f")]
    kept = [m[n] if isinstance(m, nn.ModuleDict) else getattr(m, n) for m, n in norms]
    for m, n in norms:
        setattr(m, n, nn.Identity())
    out["no_layernorm"] = report("去掉所有 LayerNorm")
    for (m, n), module in zip(norms, kept):
        setattr(m, n, module)
    print(f"  改回来之后：loss {losses(model, data).mean().item():.4f}")
    save_json("ablate", out)


# ---------------------------------------------------------------- 6. fact
# (句子, 答案, 主语)
FACTS = [("Michael Jordan plays the sport of", " basketball", "Michael Jordan"),
         ("The Eiffel Tower is located in the city of", " Paris", "The Eiffel Tower"),
         ("The Space Needle is located in the city of", " Seattle", "The Space Needle"),
         ("The capital of France is the city of", " Paris", "The capital of France")]


def fact(model):
    out = {"tried": []}
    print("== 按顺序找一句答案能进前 5 的")
    for text, answer, subject in FACTS:
        idx = encode(text)
        a = tok(answer)["input_ids"][0]
        logits = model(idx)[0][0, -1]
        p, rank = F.softmax(logits, -1)[a].item(), rank_of(logits, a)
        top = "  ".join(f"{t!r} {v:.3f}" for t, v in zip(names(logits.topk(5).indices), F.softmax(logits, -1).topk(5).values.tolist()))
        print(f"  {text!r} → {answer!r}：概率 {p:.4f}，第 {rank} 名　前 5：{top}")
        out["tried"].append({"text": text, "answer": answer, "prob": p, "rank": rank})
        if rank <= 5:
            break
    else:
        print("  四句都进不了前 5，停在这里")
        save_json("fact", out)
        return

    n_subj = encode(subject).shape[1]           # 主语在句首，占位置 0 .. n_subj - 1
    s, T = n_subj - 1, idx.shape[1]             # s：主语最后一个 token；T - 1：句子最后一个 token
    tokens = names(idx[0])
    print(f"\n选中 {text!r}；主语 = {tokens[:n_subj]}，最后一个 token 是位置 {s} 的 {tokens[s]!r}")
    _, other = wikitext()
    mean = mean_outputs(model, other)

    def prob():
        return F.softmax(model(idx)[0][0, -1], -1)[a].item()

    def mlp_at_subject(layers):
        hs = []
        for l in layers:
            def h(mod, args, o, l=l):
                o = o.clone()
                o[:, s] = mean["mlp_out"][l][s]
                return o
            hs.append(model.transformer.h[l].mlp.register_forward_hook(h))
        return hs

    windows = [list(range(i, i + 3)) for i in range(N_LAYER - 2)] + [list(range(N_LAYER))]
    base = prob()
    out.update({"text": text, "answer": answer, "base_prob": base, "tokens": tokens, "windows": windows})
    print(f"不改动时 {answer!r} 的概率 {base:.4f}")
    print("\n  层　　　　1. 主语末 token 看不到主语其他 token　2. 主语末 token 处 FFN 换平均　3. 最后一个 token 看不到主语")
    res = {"cut_inside_subject": [], "mlp_at_subject": [], "cut_subject_to_last": []}
    for layers in windows:
        with cut(model, layers, [(s, k) for k in range(s)]):
            res["cut_inside_subject"].append(prob())
        with hooked(mlp_at_subject(layers)):
            res["mlp_at_subject"].append(prob())
        with cut(model, layers, [(T - 1, k) for k in range(n_subj)]):
            res["cut_subject_to_last"].append(prob())
        label = "全部" if len(layers) == N_LAYER else f"{layers[0]}～{layers[-1]}"
        print(f"  {label:8s}" + "".join(f"{res[k][-1]:20.4f}" for k in res))
    out.update(res)
    print(f"  改回来之后：{prob():.4f}")
    save_json("fact", out)


# ---------------------------------------------------------------- 7. fact_bos
def fact_bos(model):
    """fact 里主语从位置 0 开始，而很多头本来就把大部分权重放在位置 0（见 heads）。
    切断主语时，位置 0 也一起被切掉，分不清是哪个的影响。这里在句首加 <|endoftext|>，把两者分开。"""
    _, other = wikitext()
    mean = mean_outputs(model, other)
    windows = [list(range(i, i + 3)) for i in range(N_LAYER - 2)] + [list(range(N_LAYER))]
    out = {"windows": windows, "sentences": []}
    columns = [("inside", "主语末 token 看不到主语其他 token"), ("mlp", "主语末 token 处 FFN 换平均"),
               ("carry", "最后一个 token 看不到主语"), ("inside_pos0", "对照：主语末 token 看不到位置 0"),
               ("mlp_pos0", "对照：位置 0 处 FFN 换平均"), ("carry_pos0", "对照：最后一个 token 看不到位置 0")]
    for text, answer, subject in FACTS[:2]:
        text = "<|endoftext|>" + text
        idx = encode(text)
        a = tok(answer)["input_ids"][0]
        s, T = encode(subject).shape[1], idx.shape[1]     # 主语占位置 1 .. s

        def prob():
            return F.softmax(model(idx)[0][0, -1], -1)[a].item()

        def mlp_at(layers, pos):
            def hook(l):
                def h(mod, args, o):
                    o = o.clone()
                    o[:, pos] = mean["mlp_out"][l][pos]
                    return o
                return h
            return [model.transformer.h[l].mlp.register_forward_hook(hook(l)) for l in layers]

        logits = model(idx)[0][0, -1]
        base = prob()
        top = "  ".join(f"{t!r} {v:.3f}" for t, v in zip(names(logits.topk(5).indices), F.softmax(logits, -1).topk(5).values.tolist()))
        print(f"\n======== {text!r} → {answer!r}：不改动时概率 {base:.4f}，第 {rank_of(logits, a)} 名")
        print(f"  前 5：{top}")
        print(f"  主语 = {names(idx[0, 1:s + 1])}，最后一个 token 是位置 {s}")
        for i, (_, title) in enumerate(columns):
            print(f"  {i + 1}. {title}")
        print("  层        " + "".join(f"{i + 1:>9d}" for i in range(len(columns))))
        res = {k: [] for k, _ in columns}
        for layers in windows:
            pairs = {"inside": [(s, k) for k in range(1, s)], "carry": [(T - 1, k) for k in range(1, s + 1)],
                     "inside_pos0": [(s, 0)], "carry_pos0": [(T - 1, 0)]}
            for k, _ in columns:
                if k in pairs:
                    with cut(model, layers, pairs[k]):
                        res[k].append(prob())
                else:
                    with hooked(mlp_at(layers, s if k == "mlp" else 0)):
                        res[k].append(prob())
            label = "全部" if len(layers) == N_LAYER else f"{layers[0]}～{layers[-1]}"
            print(f"  {label:8s}" + "".join(f"{res[k][-1]:9.4f}" for k, _ in columns))
        # 最后一个位置上，哪些头给「正确答案 − 错误答案」加分最多，它们在看谁
        r = contributions(model, text, answer, dict((c[1], c[2]) for c in CONTRIB)[answer])
        c, heads_ = r["cache"], []
        for l in range(N_LAYER):
            y = c["head_in"][l][0, -1]
            for h in range(N_HEAD):
                cols = slice(h * D_HEAD, (h + 1) * D_HEAD)
                p, q = r["score"](model.transformer.h[l].attn.c_proj.weight[:, cols] @ y[cols])
                heads_.append((p - q, l, h))
        heads_.sort(reverse=True)
        print("  给分数差加分最多的 5 个头，以及它们在最后一个位置看的是：")
        best = []
        for v, l, h in heads_[:5]:
            row = c["att"][l][0, h, -1]
            best.append({"head": [l, h], "diff": v, "attention": row.tolist()})
            print(f"    L{l}H{h} {v:+.3f}：" + "  ".join(f"{t!r} {w:.3f}" for t, w in zip(names(idx[0]), row.tolist())))
        parts = sorted(((p - q, n) for n, (p, q) in r["items"]), reverse=True)
        print("  给分数差加分最多的 6 个部件：" + "  ".join(f"{n} {v:+.3f}" for v, n in parts[:6]))
        out["sentences"].append({"text": text, "answer": answer, "tokens": names(idx[0]), "subject_end": s, "base_prob": base,
                                 **res, "top_heads": best, "parts": [[n, v] for v, n in parts]})
        print(f"  改回来之后：{prob():.4f}")
    save_json("fact_bos", out)


# ---------------------------------------------------------------- 7b. fact_ctrl
def fact_ctrl(model):
    """fact_bos 说「最后一个 token 看不到主语」在后几层让概率下降。换成看不到别的 token 会不会也降？再把 3 层的窗口拆成单层。"""
    windows = [list(range(i, i + 3)) for i in range(N_LAYER - 2)] + [list(range(N_LAYER))]
    for text, answer, subject in FACTS[:2]:
        text = "<|endoftext|>" + text
        idx = encode(text)
        a = tok(answer)["input_ids"][0]
        s, T = encode(subject).shape[1], idx.shape[1]     # 主语占位置 1 .. s

        def prob(layers=(), pairs=()):
            with cut(model, layers, pairs):
                return F.softmax(model(idx)[0][0, -1], -1)[a].item()

        last = lambda ks: [(T - 1, k) for k in ks]
        inside = [(s, k) for k in range(1, s)]
        print(f"\n======== {text!r} → {answer!r}：不改动时概率 {prob():.4f}")
        print(f"  主语 = {names(idx[0, 1:s + 1])}，主语与最后一个 token 之间 = {names(idx[0, s + 1:T - 1])}")
        print("  最后一个 token 看不到：1. 主语　2. 位置 0　3. 主语与最后一个 token 之间的全部 token")
        print("  层        " + "".join(f"{i:>9d}" for i in (1, 2, 3)))
        for layers in windows:
            label = "全部" if len(layers) == N_LAYER else f"{layers[0]}～{layers[-1]}"
            row = [prob(layers, last(ks)) for ks in (range(1, s + 1), [0], range(s + 1, T - 1))]
            print(f"  {label:8s}" + "".join(f"{v:9.4f}" for v in row))
        print("  每次只切一层：1. 主语末 token 看不到主语其他 token　2. 最后一个 token 看不到主语")
        for l in range(N_LAYER):
            print(f"  L{l:<7d}{prob([l], inside):9.4f}{prob([l], last(range(1, s + 1))):9.4f}")


COMMANDS = {"check": check, "heads": heads, "lens": lens, "contrib": contrib,
            "induction": induction, "compose": compose, "ablate": ablate, "fact": fact, "fact_bos": fact_bos,
            "fact_ctrl": fact_ctrl}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd not in COMMANDS:
        sys.exit(f"子命令：{' / '.join(COMMANDS)}")
    COMMANDS[cmd](load_model())
