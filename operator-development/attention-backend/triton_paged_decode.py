"""最小的分页 decode attention Triton kernel：按 block_table 一页一页地读 K、V，online softmax 累加。

一个 program 负责（请求，query head）：decode 时每个请求本步只有 1 个 query token，
q 的第 r 行就是第 r 个请求。program 按 seq_len 算出要读几页，每页：
  查 block_table[r, j] 得到物理块号（逻辑页 j -> 物理块）；
  读这一块里这个 KV head 的 [BLOCK_SIZE, HEAD_DIM] 个 K、V（不先拼成连续矩阵）；
  算分数，超出 seq_len 的位置设成 -inf（最后一页可能不满）；
  用 online softmax 更新最大值 m、分母 l、未归一化的输出 acc。
GQA：query head h 读第 h // GROUP 个 KV head。seq_len = 0（为 CUDA Graph 补齐的请求）时
一页都不读，输出 0。

KV cache 的布局与《attention 后端与 KV cache》第四章第 1 节一致：逻辑形状 [B, H, N, C]
（C = K 的 D 个数接 V 的 D 个数），用 kv.transpose(1, 2).split(D, dim=-1) 拆出
key_cache、value_cache，各 [B, N, H, D]，按步长寻址，LBNHC、LBHNC 两种物理布局都能读。

依赖：torch、triton>=3.8。
运行：
  有 NVIDIA GPU：python triton_paged_decode.py
  没有 GPU：    TRITON_INTERPRET=1 python triton_paged_decode.py
               （解释器在 CPU 上逐个 program 执行，慢，所以默认尺寸很小，几秒内跑完）
对拍：同目录 paged_attention.py 的 paged_attention（第三章第 3 节，先 gather 成连续历史再算）。
只对拍，不计时。
"""

import math

import torch
import triton
import triton.language as tl

from paged_attention import paged_attention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def paged_decode_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, seq_lens_ptr, o_ptr, scale,
                        stride_qt, stride_qh, stride_kb, stride_kn, stride_kh,
                        stride_vb, stride_vn, stride_vh, stride_bt, stride_ot, stride_oh,
                        GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr):
    req = tl.program_id(0)                       # 第几个请求，也是 q 的第几行
    qh = tl.program_id(1)                        # 第几个 query head
    kvh = qh // GROUP                            # GQA：GROUP 个 query head 共用一个 KV head
    seq_len = tl.load(seq_lens_ptr + req)
    offs_n = tl.arange(0, BLOCK_SIZE)            # 页内第几个 token
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + req * stride_qt + qh * stride_qh + offs_d).to(tl.float32)
    m = tl.full((1,), float("-inf"), tl.float32)  # 目前见过的最大分数
    l = tl.zeros((1,), tl.float32)                # sum(exp(分数 - m))
    acc = tl.zeros((HEAD_DIM,), tl.float32)       # sum(exp(分数 - m) * v)，未归一化
    for j in range(0, tl.cdiv(seq_len, BLOCK_SIZE)):            # 第 j 页
        blk = tl.load(bt_ptr + req * stride_bt + j).to(tl.int64)  # 逻辑页 j -> 物理块号
        valid = j * BLOCK_SIZE + offs_n < seq_len               # 最后一页可能不满
        k = tl.load(k_ptr + blk * stride_kb + offs_n[:, None] * stride_kn
                    + kvh * stride_kh + offs_d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)  # [BLOCK_SIZE, HEAD_DIM]
        v = tl.load(v_ptr + blk * stride_vb + offs_n[:, None] * stride_vn
                    + kvh * stride_vh + offs_d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * scale                # [BLOCK_SIZE] 个分数
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)                                 # 旧的 l、acc 要缩小的倍数
        p = tl.exp(s - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m = m_new
    out = acc / tl.where(l > 0, l, 1.0)          # seq_len = 0 时 acc 是 0，输出 0
    tl.store(o_ptr + req * stride_ot + qh * stride_oh + offs_d, out.to(o_ptr.dtype.element_ty))


def paged_decode_triton(query, key_cache, value_cache, block_table, seq_lens, scale, out=None):
    """query: [R, Hq, D]（每个请求 1 行）；key_cache、value_cache: [B, N, Hkv, D] 的视图；
    block_table: [R, 每请求最多页数] int32；seq_lens: [R] int32。"""
    R, Hq, D = query.shape
    _, N, Hkv, _ = key_cache.shape
    assert Hq % Hkv == 0 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert query.stride(2) == 1 and D == triton.next_power_of_2(D) and N == triton.next_power_of_2(N)
    if out is None:                              # vLLM 会传进预分配好的 output
        out = torch.empty_like(query)
    paged_decode_kernel[(R, Hq)](
        query, key_cache, value_cache, block_table, seq_lens, out, scale,
        query.stride(0), query.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        block_table.stride(0), out.stride(0), out.stride(1),
        GROUP=Hq // Hkv, BLOCK_SIZE=N, HEAD_DIM=D)
    return out


# ---------------------------------------------------------------------------
# 对拍
# ---------------------------------------------------------------------------
def check(name, layout, seq_lens, num_q_heads, num_kv_heads, head_dim, block_size,
          num_blocks, seed):
    g = torch.Generator().manual_seed(seed)
    R, D = len(seq_lens), head_dim
    # 块表：0 号块留作空块；每个请求按需要的页数分到互不相同的物理块，顺序是乱的
    pages = [math.ceil(s / block_size) for s in seq_lens]
    perm = (torch.randperm(num_blocks - 1, generator=g) + 1).tolist()
    block_table = torch.zeros(R, max(pages), dtype=torch.int32)
    for r, n in enumerate(pages):
        block_table[r, :n] = torch.tensor(perm[:n], dtype=torch.int32)
        perm = perm[n:]
    # 整块 KV cache 都填随机数：没用到的槽位也有值，掩码错了结果就会错
    if layout == "LBNHC":   # 物理顺序 B、N、H、C
        phys = torch.randn(num_blocks, block_size, num_kv_heads, 2 * D, generator=g)
    else:                   # LBHNC：物理顺序 B、H、N、C
        phys = torch.randn(num_blocks, num_kv_heads, block_size, 2 * D, generator=g)
    query = torch.randn(R, num_q_heads, D, generator=g)
    lens = torch.tensor(seq_lens, dtype=torch.int32)
    scale = 1 / math.sqrt(D)

    def split_kv(buf):
        kv = buf.permute(0, 2, 1, 3) if layout == "LBNHC" else buf   # 逻辑形状 [B, H, N, C]
        return kv.transpose(1, 2).split(D, dim=-1)                   # 各 [B, N, H, D]，不连续

    key_cache, value_cache = split_kv(phys)
    ref = paged_attention(query, key_cache, value_cache, block_table.long(),
                          torch.arange(R + 1), lens.long(), scale)   # 每个请求 1 行 query
    # 先把整块缓冲区搬到设备上再拆，kernel 看到的才是真实的步长
    key_dev, value_dev = split_kv(phys.to(DEVICE))
    out = paged_decode_triton(query.to(DEVICE), key_dev, value_dev,
                              block_table.to(DEVICE), lens.to(DEVICE), scale).cpu()
    err = (out - ref).abs().max().item()
    ok = torch.allclose(out, ref, rtol=1e-4, atol=1e-5)
    pad_zero = all(out[r].abs().max().item() == 0 for r in range(R) if seq_lens[r] == 0)
    print(f"{name}：{layout}，key_cache 步长 {tuple(key_dev.stride())}，"
          f"{num_q_heads} 个 query head / {num_kv_heads} 个 KV head，block_size {block_size}")
    print(f"  seq_lens {seq_lens}，block_table 第 0 行 {block_table[0].tolist()}")
    print(f"  最大绝对误差 {err:.2e}，allclose(rtol=1e-4, atol=1e-5): {ok}，"
          f"seq_len=0 的行全为 0: {pad_zero}")


if __name__ == "__main__":
    print(f"device = {DEVICE}")
    check("GQA 每组 2 个", "LBNHC", [7, 4, 9, 13, 0], num_q_heads=4, num_kv_heads=2,
          head_dim=8, block_size=4, num_blocks=16, seed=0)
    check("GQA 每组 4 个", "LBHNC", [1, 8, 17, 0, 30], num_q_heads=8, num_kv_heads=2,
          head_dim=16, block_size=8, num_blocks=12, seed=1)
