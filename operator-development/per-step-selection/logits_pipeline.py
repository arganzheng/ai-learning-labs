"""采样之前对 logits 的改写：bitmask、logit bias、惩罚、温度、min-p，再到 top-k / top-p。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第七章。例子沿用 sampling.py 的 R0 和 R4。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python logits_pipeline.py（无参数，没有随机数）

各步的顺序照 vLLM v0.35.0 的 GPU model runner。
"""

import math

import torch

from sampling import INF, LOGITS, V, filter_by_sort, r4


# ---------- 第七章第 1 节：bitmask ----------
def make_bitmask(allowed, vocab_size):
    """第 j 个 int32 的第 i 位管编号 32j + i 的词，1 表示允许。"""
    words = [0] * ((vocab_size + 31) // 32)
    for t in allowed:
        words[t // 32] |= 1 << (t % 32)
    # 最高位是 1 时按有符号 int32 存
    words = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
    return torch.tensor(words, dtype=torch.int32)


def apply_bitmask(row, bitmask):
    bits = (bitmask[:, None] >> torch.arange(32, dtype=torch.int32)[None, :]) & 1
    return row.masked_fill(bits.reshape(-1)[:len(row)] == 0, -INF)


# ---------- 第七章第 2 节：其余几步 ----------
def apply_logit_bias(row, bias):                       # bias: {词的编号: 加多少}
    row = row.clone()
    for t, b in bias.items():
        row[t] += b
    return row


def apply_penalties(row, in_prompt, out_counts, rep, freq, pres):
    """in_prompt：prompt 里出现过的词；out_counts：{词: 已经输出过几次}。"""
    row = row.clone()
    for t in range(len(row)):
        n = out_counts.get(t, 0)
        if t in in_prompt or n > 0:
            row[t] = row[t] / rep if row[t] > 0 else row[t] * rep
        row[t] -= freq * n + pres * (n > 0)
    return row


def apply_min_p(row, min_p):
    return row.masked_fill(row < row.max() + math.log(min_p), -INF)


def top_k_top_p(row, k, p):
    return filter_by_sort(row[None], torch.tensor([k]), torch.tensor([p]))[0]


def main():
    print("== bitmask（R4，只允许词 1、3、4）==")
    row = LOGITS[4]
    bm = make_bitmask([1, 3, 4], V)
    print(bm.tolist(), bin(int(bm[0])))
    print(r4(apply_bitmask(row, bm).tolist()))
    print("40 个词，允许 0、31、33：", make_bitmask([0, 31, 33], 40).tolist())

    print("== 先屏蔽再 top-k，和反过来（R4，top-k = 3）==")
    print("先屏蔽", r4(top_k_top_p(apply_bitmask(row, bm), 3, 1.0).tolist()))
    print("后屏蔽", r4(apply_bitmask(top_k_top_p(row, 3, 1.0), bm).tolist()))

    print("== 每一步都用上（R0 那行 logits）==")
    z = apply_bitmask(LOGITS[0], make_bitmask([0, 1, 2, 3, 4], V))
    print("bitmask    ", r4(z.tolist()))
    z = apply_logit_bias(z, {3: 1.5})
    print("logit bias ", r4(z.tolist()))
    z = apply_penalties(z, in_prompt={0}, out_counts={1: 2}, rep=1.2, freq=0.1, pres=0.2)
    print("惩罚       ", r4(z.tolist()))
    z = z / 0.5
    print("温度       ", r4(z.tolist()))
    z = apply_min_p(z, 0.1)
    print("min-p      ", r4(z.tolist()))
    z = top_k_top_p(z, 3, 0.9)
    print("top-k/top-p", r4(z.tolist()))
    print("概率       ", r4(z.softmax(-1).tolist()))


if __name__ == "__main__":
    main()
