"""采样之前对 logits 的改写：结构化输出的 bitmask、logit bias、重复惩罚、温度、min-p、top-k / top-p。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第六章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python logits_pipeline.py（无参数，没有随机数）

各步的顺序照 vLLM v0.35.0 的 GPU model runner：bitmask 在进入 Sampler 之前，
Sampler 里依次是 logit bias、惩罚、（自定义 processor）、温度、min-p、top-k / top-p。
每一段的打印语句和文章里对应代码块的调用代码逐字相同。
"""

import math

import torch

NEG_INF = float("-inf")


# ---------- 第六章第 2 节：bitmask ----------
def make_bitmask(allowed, vocab_size):
    """allowed：允许的 token 编号。第 j 个 int32 的第 i 位管 token 32j + i，1 表示允许。"""
    words = [0] * ((vocab_size + 31) // 32)
    for t in allowed:
        words[t // 32] |= 1 << (t % 32)
    # 第 31 位为 1 时按有符号 int32 存（和 xgrammar 的 int32 数组一致）
    words = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
    return torch.tensor(words, dtype=torch.int32)

def apply_bitmask(logits, bitmask):
    V = logits.shape[-1]
    bits = torch.arange(32, dtype=torch.int32)
    allowed = ((bitmask[:, None] >> bits[None, :]) & 1).reshape(-1)[:V] == 1
    return logits.masked_fill(~allowed, NEG_INF)


# ---------- 第六章第 3 节：Sampler 里的几步 ----------
def apply_logit_bias(logits, bias):              # bias: {token: 加多少}
    logits = logits.clone()
    for t, b in bias.items():
        logits[t] += b
    return logits

def apply_penalties(logits, seen_prompt, out_counts, rep, freq, pres):
    """seen_prompt：prompt 里出现过的 token；out_counts：{token: 已输出次数}。"""
    logits = logits.clone()
    for t in range(logits.shape[-1]):
        cnt = out_counts.get(t, 0)
        if rep != 1.0 and (t in seen_prompt or cnt > 0):
            logits[t] = logits[t] / rep if logits[t] > 0 else logits[t] * rep
        logits[t] -= freq * cnt
        logits[t] -= pres * (1.0 if cnt > 0 else 0.0)
    return logits

def apply_min_p(logits, min_p):
    threshold = logits.max() + math.log(min_p)
    return logits.masked_fill(logits < threshold, NEG_INF)

def top_k_top_p_row(logits, k, p):
    order = torch.argsort(logits, descending=True)
    keep = order[:k]
    probs = torch.softmax(logits[keep], dim=-1)
    acc, kept = 0.0, []
    for i, t in enumerate(keep.tolist()):
        if logits[t] == NEG_INF:
            break
        kept.append(t)
        acc += float(probs[i])
        if acc >= p:
            break
    out = torch.full_like(logits, NEG_INF)
    out[kept] = logits[kept]
    return out


def show(name, x):
    print(f"{name:<14}", [("-inf" if v == NEG_INF else round(v, 4)) for v in x.tolist()])


def main():
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -2.0])

    print("== 第六章第 2 节：bitmask ==")
    bm = make_bitmask([1, 3, 4], vocab_size=6)
    print(bm.tolist(), bin(int(bm[0])))
    z = apply_bitmask(logits, bm)
    show("masked", z)
    print(make_bitmask([0, 31, 33], vocab_size=40).tolist())

    print("== 第六章第 2 节：先 bitmask 后 top-k，和反过来 ==")
    a = top_k_top_p_row(apply_bitmask(logits / 0.5, bm), k=3, p=1.0)
    b = apply_bitmask(top_k_top_p_row(logits / 0.5, k=3, p=1.0), bm)
    show("mask->topk", a)
    show("topk->mask", b)

    print("== 第六章第 3 节：一步里的顺序 ==")
    z = apply_bitmask(logits, make_bitmask([0, 1, 2, 3, 4], vocab_size=6))
    show("bitmask", z)
    z = apply_logit_bias(z, {3: 1.5})
    show("logit_bias", z)
    z = apply_penalties(z, seen_prompt={0}, out_counts={1: 2}, rep=1.2, freq=0.1, pres=0.2)
    show("penalties", z)
    z = z / 0.5
    show("temperature", z)
    z = apply_min_p(z, min_p=0.1)
    show("min_p", z)
    z = top_k_top_p_row(z, k=3, p=0.9)
    show("top_k_top_p", z)
    show("probs", torch.softmax(z, dim=-1))


if __name__ == "__main__":
    main()
