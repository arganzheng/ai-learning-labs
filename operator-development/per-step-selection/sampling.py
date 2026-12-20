"""采样：手算例子、top-k / top-p 过滤 + 抽样、Gumbel-max、每请求 seed、不存状态的噪声。

对应文章《算子开发（06）：每步动态选择的算子——all-reduce 与采样》第八、九章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python sampling.py（无参数；固定了种子，重跑输出不变）

每一段的打印语句和文章里对应代码块的调用代码逐字相同。
"""

import math

import torch


# ---------- 第九章第 1 节：top-k / top-p 过滤 ----------
def apply_top_k_top_p(logits, k, p):
    """logits: [B, V]；k: [B] 整数；p: [B] 浮点。"""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)   # 升序
    V = logits.shape[-1]
    kth = logits_sort.gather(1, (V - k).unsqueeze(1))
    logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
    mask = probs_sum <= (1 - p).unsqueeze(1)
    mask[:, -1] = False                                               # 至少留一个
    logits_sort = logits_sort.masked_fill(mask, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, logits_idx, logits_sort)


# ---------- 第九章第 2 节：两种抽法 ----------
def sample_multinomial(logits, generator=None):
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).view(-1)


def sample_gumbel(logits, generator=None):
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)


# ---------- 第九章第 3 节：每请求一个 generator ----------
def sample_gumbel_per_request(logits, generators):
    """generators: {行号: torch.Generator}；没有的行用全局随机源。"""
    u = torch.rand(logits.shape, dtype=torch.float64)
    for i, gen in generators.items():
        u[i] = torch.rand(logits.shape[-1], generator=gen, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)


def run(batch_rows, my_index):
    gens = {my_index: torch.Generator().manual_seed(42)}
    logits = torch.stack(batch_rows)
    return [int(sample_gumbel_per_request(logits, gens)[my_index]) for _ in range(8)]


# ---------- 第九章第 4 节：不存状态的噪声 ----------
def _splitmix64(z):
    mask = (1 << 64) - 1
    z = (z + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def counter_uniform(seed, pos, token_id):
    h = _splitmix64(seed & ((1 << 64) - 1))
    h = _splitmix64(h ^ pos)
    h = _splitmix64(h ^ token_id)
    return ((h >> 11) + 0.5) / (1 << 53)          # (0, 1) 开区间


def sample_gumbel_counter(logits_row, seed, pos, temperature=1.0):
    best, best_i = -math.inf, -1
    for i, zi in enumerate(logits_row.tolist()):
        if zi == -math.inf:
            continue
        if temperature != 0.0:
            u = counter_uniform(seed, pos, i)
            zi = zi / temperature - math.log(-math.log(u))
        if zi > best:
            best, best_i = zi, i
    return best_i


def main():
    torch.manual_seed(0)

    print("== 第九章第 1 节：过滤 ==")
    z = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0, -2.0]]) / 0.5
    f = apply_top_k_top_p(z, torch.tensor([3]), torch.tensor([0.9]))
    print(f[0].tolist())
    print([round(v, 4) for v in f.softmax(-1)[0].tolist()])

    print("== 第九章第 2 节：两种抽法 ==")
    N = 200_000
    big = f.expand(N, -1)
    a = sample_multinomial(big, torch.Generator().manual_seed(0))
    b = sample_gumbel(big, torch.Generator().manual_seed(0))
    print((torch.bincount(a, minlength=6) / N).tolist())
    print((torch.bincount(b, minlength=6) / N).tolist())

    print("== 第九章第 3 节：每请求 seed ==")
    row, other = z[0], torch.randn(6)
    print(run([row], 0))
    print(run([other, row], 1))
    print(run([row, other, other], 0))

    print("== 第九章第 4 节：不存状态的噪声 ==")
    print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
    print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
    print([sample_gumbel_counter(z[0], seed=43, pos=p) for p in range(10)])
    print(sample_gumbel_counter(z[0], seed=42, pos=0, temperature=0.0))
    cnt = [0] * 6
    for s in range(20000):
        cnt[sample_gumbel_counter(f[0], seed=s, pos=0)] += 1
    print([c / 20000 for c in cnt])

    print("== 附加：第八章第 3 节的 Gumbel-max 手算 ==")
    for u in ([0.30, 0.95], [0.30, 0.60]):
        g = [-math.log(-math.log(v)) for v in u]
        s = [4.0 + g[0], 2.0 + g[1]]
        print(u, [round(v, 4) for v in g], [round(v, 4) for v in s],
              "token", 0 if s[0] > s[1] else 1)


if __name__ == "__main__":
    main()
