"""Gumbel-max 抽样的两个 Triton kernel：每块求最大，再把各块的结果合起来。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第三章第 4 节。
依赖：torch、triton>=3.8。
运行：
  没有 GPU：TRITON_INTERPRET=1 python triton_gumbel.py（解释器在 CPU 上逐个 program 执行）
  有 GPU：  python triton_gumbel.py
噪声的算法和 sampling.py 的 noise 相同，两边逐个词比对。
"""

import torch
import triton
import triton.language as tl

from sampling import (ALLOWED, INF, LOGITS, TEMP, TOP_K, TOP_P, V, filter_by_sort, noise,
                      sample_row)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def mix(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def block_max_kernel(logits_ptr, seed_ptr, pos_ptr, temp_ptr, max_ptr, idx_ptr,
                     vocab, num_blocks, BLOCK: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    mask = token < vocab
    z = tl.load(logits_ptr + row * vocab + token, mask=mask, other=-float("inf"))
    if tl.load(temp_ptr + row) != 0.0:                    # 贪心的行不加噪声
        seed = tl.load(seed_ptr + row).to(tl.uint32)
        pos = tl.load(pos_ptr + row).to(tl.uint32)
        h = mix(mix(mix(seed) ^ pos) ^ token.to(tl.uint32))
        u = ((h >> 8).to(tl.float32) + 0.5) / 16777216.0
        z = z - tl.log(-tl.log(u))
    best, i = tl.max(z, axis=0, return_indices=True)
    tl.store(max_ptr + row * num_blocks + block, best)
    tl.store(idx_ptr + row * num_blocks + block, block * BLOCK + i)


@triton.jit
def combine_kernel(max_ptr, idx_ptr, out_ptr, num_blocks, N: tl.constexpr):
    row = tl.program_id(0)
    block = tl.arange(0, N)
    best = tl.load(max_ptr + row * num_blocks + block, mask=block < num_blocks, other=-float("inf"))
    _, i = tl.max(best, axis=0, return_indices=True)
    tl.store(out_ptr + row, tl.load(idx_ptr + row * num_blocks + i))


def gumbel_sample(logits, seed, pos, temp, block=4):
    B, vocab = logits.shape
    n = triton.cdiv(vocab, block)
    block_max = torch.empty(B, n, device=logits.device)
    block_idx = torch.empty(B, n, dtype=torch.int32, device=logits.device)
    out = torch.empty(B, dtype=torch.int32, device=logits.device)
    block_max_kernel[(B, n)](logits, seed, pos, temp, block_max, block_idx, vocab, n, BLOCK=block)
    combine_kernel[(B,)](block_max, block_idx, out, n, N=triton.next_power_of_2(n))
    return out, block_max, block_idx


def main():
    print("设备", DEVICE)
    z = LOGITS / torch.where(TEMP == 0, 1.0, TEMP)[:, None]
    z[4, [t for t in range(V) if t not in ALLOWED[4]]] = -INF
    z = filter_by_sort(z, TOP_K, TOP_P).contiguous()
    seed = torch.tensor([11, 22, 42, 33, 44], dtype=torch.int32)      # 没给 seed 的入队时随机分配
    pos = torch.tensor([3, 5, 5, 7, 9], dtype=torch.int32)
    out, m, i = gumbel_sample(*(t.to(DEVICE) for t in (z, seed, pos, TEMP)))
    for r in range(5):
        print(f"R{r} 各块最大 {[round(v, 2) for v in m[r].tolist()]} 在 {i[r].tolist()} -> {int(out[r])}")
    ref = [sample_row(z[r].tolist(), int(seed[r]), int(pos[r]), greedy=TEMP[r] == 0) for r in range(5)]
    print("和 Python 版相同", out.tolist() == ref)

    n = 400                                                            # 同一行，400 个 seed
    seeds = torch.arange(n, dtype=torch.int32)
    many = z[2:3].repeat(n, 1).contiguous()
    args = (many, seeds, torch.full((n,), 5, dtype=torch.int32), torch.ones(n))
    out4, _, _ = gumbel_sample(*(t.to(DEVICE) for t in args), block=4)
    out2, _, _ = gumbel_sample(*(t.to(DEVICE) for t in args), block=2)
    ref = [sample_row(z[2].tolist(), s, 5) for s in range(n)]
    print("400 个 seed 和 Python 版相同", out4.tolist() == ref, "换个块大小也相同", out2.tolist() == ref)


if __name__ == "__main__":
    main()
