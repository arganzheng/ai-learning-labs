"""采样：过滤、两种抽法、每个请求的 seed，以及两种不排序的过滤。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第二至五章。
例子：一批 5 个请求 R0–R4 共 7 个 token（R0 有 3 个，其余各 1 个），每个请求只有最后一个
token 的那行 logits 进采样，所以是 5 行。词表 6 个词。

依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python sampling.py（无参数；固定了种子，重跑输出不变）
"""

import math

import torch

INF = float("inf")
V = 6
LOGITS = torch.tensor([
    [2.00, 1.00, 0.50, 0.00, -1.00, -2.00],    # R0
    [0.69, 1.95, 0.00, 2.30, 1.32, 0.22],      # R1：概率约 8% 28% 4% 40% 15% 5%
    [1.00, 2.00, 0.00, 1.50, -1.00, 0.50],     # R2
    [0.50, 0.00, 3.00, 1.00, -1.00, 2.00],     # R3
    [3.00, 1.00, 2.50, 2.00, 0.00, -1.00],     # R4
])
#                R0    R1    R2    R3    R4
TEMP = torch.tensor([0.5, 1.0, 1.0, 0.0, 1.0])
TOP_K = torch.tensor([3, V, V, V, 3])          # V 表示不限
TOP_P = torch.tensor([0.9, 0.8, 0.9, 1.0, 1.0])
SEED = [None, None, 42, None, None]
ALLOWED = [None, None, None, None, [1, 3, 4]]  # R4 的语法这一步只允许这三个词


# ---------- 第三章第 1 节：排序版过滤 ----------
def filter_by_sort(logits, k, p):
    """logits: [B, V]；k: [B] 整数；p: [B] 浮点。"""
    s, idx = logits.sort(dim=-1)                                   # 从小到大
    kth = s.gather(1, (logits.shape[-1] - k).unsqueeze(1))
    s = s.masked_fill(s < kth, -INF)                               # top-k
    tail = s.softmax(-1).cumsum(-1) <= (1 - p).unsqueeze(1)
    tail[:, -1] = False                                            # 至少留一个
    s = s.masked_fill(tail, -INF)                                  # top-p
    return torch.empty_like(logits).scatter_(-1, idx, s)           # 放回原位置


# ---------- 第三章第 2 节：两种抽法 ----------
def sample_multinomial(logits, generator=None):
    return torch.multinomial(logits.softmax(-1), 1, generator=generator).view(-1)


def sample_gumbel(logits, generator=None):
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(-1)


# ---------- 第三章第 3 节：噪声由（seed，位置，词的编号）算出 ----------
def mix(h):
    """把 32 位整数打散（MurmurHash3 的收尾步骤）。"""
    h ^= h >> 16
    h = h * 0x85EBCA6B & 0xFFFFFFFF
    h ^= h >> 13
    h = h * 0xC2B2AE35 & 0xFFFFFFFF
    return h ^ (h >> 16)


def noise(seed, pos, token):
    h = mix(mix(mix(seed) ^ pos) ^ token)
    u = ((h >> 8) + 0.5) / (1 << 24)           # 落在 0 和 1 之间，取不到两端
    return -math.log(-math.log(u))


def sample_row(row, seed, pos, greedy=False):
    best, best_i = -INF, -1
    for i, z in enumerate(row):
        if z == -INF:
            continue
        s = z if greedy else z + noise(seed, pos, i)
        if s > best:
            best, best_i = s, i
    return best_i


# ---------- 第四章第 1 节：不排序，找一个门槛（top-k） ----------
def topk_threshold(row, k, log=None):
    """找一个门槛，使得大于它的数正好 k 个（没有相等的数时）。"""
    finite = [z for z in row if z > -INF]
    if len(finite) <= k:
        return -INF
    lo, hi = min(finite), max(finite)
    while True:
        a, b = lo + (hi - lo) / 3, lo + (hi - lo) * 2 / 3
        na, nb = sum(z > a for z in row), sum(z > b for z in row)
        if log is not None:
            log.append((round(lo, 2), round(hi, 2), round(a, 2), na, round(b, 2), nb))
        if na == k:
            return a
        if nb == k:
            return b
        if nb > k:
            lo = b
        elif na > k:
            lo = a
        if na < k:
            hi = a
        elif nb < k:
            hi = b


# ---------- 第四章第 2 节：不排序，先抽再核对（top-k + top-p） ----------
def sample_then_check(probs, k, p, draws, log=None):
    """probs：一行概率。draws：依次取用的均匀随机数。"""
    low, high, total = 0.0, 1.0, 1.0
    while True:
        u, acc = next(draws) * total, 0.0
        for i, q in enumerate(probs):                       # 在概率大于 low 的词里抽一个
            if q > low:
                acc, x = acc + q, i
                if acc > u:
                    break
        mid = (probs[x] + high) / 2
        bigger = [q for q in probs if q > probs[x]]         # 比它大的有几个、加起来多少
        above = [q for q in probs if q > mid]
        ok = len(bigger) < k and sum(bigger) < p
        if log is not None:
            log.append((round(low, 3), x, round(sum(bigger), 3), ok))
        if ok:
            return x
        if len(above) < k and sum(above) < p:
            low, high, total = probs[x], mid, sum(bigger)   # 不大于它的全部排除
        else:
            low, total = mid, sum(above)                    # 连中点都太低，直接跳到中点


def freq(tokens):
    return [round(v, 4) for v in (torch.bincount(tokens, minlength=V) / len(tokens)).tolist()]


def r4(row):
    return ["-inf" if v == -INF else round(v, 4) for v in row]


def main():
    z = LOGITS / torch.where(TEMP == 0, 1.0, TEMP)[:, None]
    for i, allowed in enumerate(ALLOWED):
        if allowed is not None:
            z[i, [t for t in range(V) if t not in allowed]] = -INF
    f = filter_by_sort(z, TOP_K, TOP_P)

    print("== 过滤后的 5 行 ==")
    for i in range(5):
        print(f"R{i}", r4(f[i].tolist()), r4(f[i].softmax(-1).tolist()))

    print("== 两种抽法各抽 20 万次（R0）==")
    big = f[0].expand(200_000, V)
    print("理论    ", r4(f[0].softmax(-1).tolist()))
    print("按概率抽", freq(sample_multinomial(big, torch.Generator().manual_seed(0))))
    print("Gumbel  ", freq(sample_gumbel(big, torch.Generator().manual_seed(0))))

    print("== 全局发生器：R2 单独一批，和 R0、R1 拼在一批 ==")
    gen = torch.Generator().manual_seed(0)
    g = -torch.log(-torch.log(torch.rand(3, V, generator=gen, dtype=torch.float64)))
    for name, i in (("单独一批（第 1 行）", 0), ("拼批后（第 3 行）", 2)):
        s = f[2].double() + g[i]
        print(name, "噪声", [round(v, 2) for v in g[i].tolist()], "->", int(s.argmax()))

    print("== 噪声由 (seed, 位置, 编号) 算出（R2，seed = 42）==")
    row = f[2].tolist()
    print("位置 5 的噪声", [round(noise(42, 5, t), 2) for t in range(V)])
    print("加上 logits  ", r4([a + noise(42, 5, t) for t, a in enumerate(row)]))
    print("位置 5–14", [sample_row(row, 42, pos) for pos in range(5, 15)])
    print("再来一遍 ", [sample_row(row, 42, pos) for pos in range(5, 15)])
    print("seed = 43", [sample_row(row, 43, pos) for pos in range(5, 15)])
    print("贪心（R3）", sample_row(f[3].tolist(), 0, 5, greedy=True))
    t = torch.tensor([sample_row(row, s, 5) for s in range(50_000)])
    print("理论      ", r4(f[2].softmax(-1).tolist()))
    print("5 万个 seed", freq(t))

    print("== 找门槛（R0，top-k = 3）==")
    log = []
    print("门槛", round(topk_threshold(z[0].tolist(), 3, log), 2))
    for step in log:
        print("  区间 [%s, %s]：大于 %s 的有 %s 个，大于 %s 的有 %s 个" % step)

    print("== 先抽再核对（R1，top-p = 0.8）==")
    probs = z[1].softmax(-1).tolist()
    print("概率", [round(v, 3) for v in probs])
    log = []
    print("输出", sample_then_check(probs, V, 0.8, iter([0.97, 0.05, 0.60]), log))
    for low, x, m, ok in log:
        print(f"  在概率大于 {low} 的词里抽到 {x}，比它大的加起来 {m}，{'留下' if ok else '重抽'}")
    draws = iter(torch.rand(1_000_000, generator=torch.Generator().manual_seed(0),
                            dtype=torch.float64).tolist())
    rounds, out = [], []
    for _ in range(100_000):
        log = []
        out.append(sample_then_check(probs, V, 0.8, draws, log))
        rounds.append(len(log))
    print("理论    ", r4(f[1].softmax(-1).tolist()))
    print("10 万次 ", freq(torch.tensor(out)), "平均", round(sum(rounds) / len(rounds), 2), "轮")

    print("== Gumbel-max 手算 ==")
    for u0, u1 in ((0.30, 0.95), (0.30, 0.60)):
        g = [-math.log(-math.log(v)) for v in (u0, u1)]
        print((u0, u1), [round(v, 2) for v in g], [round(4 + g[0], 2), round(2 + g[1], 2)])


if __name__ == "__main__":
    main()
