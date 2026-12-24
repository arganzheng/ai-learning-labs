"""带分页 KV cache 的 attention 的最小实现：分配、按 slot_mapping 写入、按 block_table 读回、
和「不分页、直接拼接历史」的结果比较。prefill、decode、混合 batch 都跑一遍。

依赖：只要 PyTorch 2.1 及以上（scaled_dot_product_attention 的 scale 参数是 2.1 加的；
CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU 和其他包。
运行：python paged_attention.py（几秒钟；随机种子固定为 0，重跑输出不变）
输出：手算例子两行，5 个请求 7 个 token 的元数据，R1 逐页读的中间量，再是三步各一行的 slot_mapping、seq_lens、与对照实现的最大误差；
误差不小于 1e-5 时断言失败。

对应文章：《算子开发（05）：attention 后端与 KV cache》第二、三章。
"""

import math

import torch
import torch.nn.functional as F

PAD_SLOT_ID = -1  # 补齐出来的 token 没有 slot，写入时跳过


# ---------- (a) 分配 ----------

def alloc_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32):
    """K、V 各一块：[num_blocks, block_size, num_kv_heads, head_dim]。"""
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    return torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)


# ---------- (b) 写入 ----------

def compute_slot_mapping(block_table, query_start_loc, positions, block_size):
    """每个本步 token 一个 slot 号：slot = 块号 * block_size + 块内偏移。"""
    slot_mapping = torch.full((positions.shape[0],), PAD_SLOT_ID, dtype=torch.long)
    for r in range(query_start_loc.shape[0] - 1):
        start, end = int(query_start_loc[r]), int(query_start_loc[r + 1])
        pos = positions[start:end]
        block_numbers = block_table[r, pos // block_size]
        slot_mapping[start:end] = block_numbers * block_size + pos % block_size
    return slot_mapping


def write_kv(key_cache, value_cache, key, value, slot_mapping):
    """把本步的 K、V 原地写进 cache。token 数以 slot_mapping 的长度为准。"""
    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape
    k_flat = key_cache.view(num_blocks * block_size, num_kv_heads, head_dim)
    v_flat = value_cache.view(num_blocks * block_size, num_kv_heads, head_dim)
    n = slot_mapping.shape[0]
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    k_flat[slots] = key[:n][valid]
    v_flat[slots] = value[:n][valid]


# ---------- (c) 读取并计算 ----------

def gather_history(cache, block_ids, seq_len):
    """按一个请求的块号把它的前 seq_len 个 token 取出来：[seq_len, num_kv_heads, head_dim]。"""
    block_size = cache.shape[1]
    num_used = (seq_len + block_size - 1) // block_size
    pages = cache[block_ids[:num_used]]
    return pages.reshape(num_used * block_size, *cache.shape[2:])[:seq_len]


def attend(q, k, v, scale, context_len):
    """q: [Lq, Hq, D]，第 i 行的位置是 context_len + i；k、v: [Lk, Hkv, D]。"""
    num_q, num_q_heads, _ = q.shape
    num_k, num_kv_heads, _ = k.shape
    group = num_q_heads // num_kv_heads  # GQA：group 个 q head 共用一个 KV head
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    q_pos = context_len + torch.arange(num_q).unsqueeze(1)
    k_pos = torch.arange(num_k).unsqueeze(0)
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))  # 因果掩码
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v)


def paged_attention(query, key_cache, value_cache, block_table, query_start_loc,
                    seq_lens, scale):
    """一个 batch 的 attention。query 可以带补齐行，补齐行的输出保持 0。"""
    out = torch.zeros_like(query)
    for r in range(seq_lens.shape[0]):
        start, end = int(query_start_loc[r]), int(query_start_loc[r + 1])
        seq_len = int(seq_lens[r])
        k = gather_history(key_cache, block_table[r], seq_len)
        v = gather_history(value_cache, block_table[r], seq_len)
        context_len = seq_len - (end - start)
        out[start:end] = attend(query[start:end], k, v, scale, context_len)
    return out


# ---------- (d) 对照：不分页，直接拼接历史 ----------

def reference_attention(q, k_full, v_full, scale, context_len):
    """用 PyTorch 自带的 scaled_dot_product_attention 在连续的历史上算。"""
    num_q, num_q_heads, _ = q.shape
    group = num_q_heads // k_full.shape[1]
    k = k_full.repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, Lk, D]
    v = v_full.repeat_interleave(group, dim=1).transpose(0, 1)
    q_pos = context_len + torch.arange(num_q).unsqueeze(1)
    k_pos = torch.arange(k_full.shape[0]).unsqueeze(0)
    mask = k_pos <= q_pos  # True 表示看得见
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k, v, attn_mask=mask, scale=scale
    )
    return out.transpose(0, 1)


# ---------- 手算例子：2 个 head、3 个 token、head_dim 2 ----------

def hand_example():
    q = torch.tensor([[[1.0, 1.0], [2.0, 0.0]]])  # [1, 2, 2]：本步 1 个 token、2 个 head
    k = torch.tensor([
        [[1.0, 0.0], [1.0, 1.0]],   # t0：head 0、head 1
        [[0.0, 2.0], [0.0, 1.0]],   # t1
        [[1.0, 1.0], [-1.0, 0.0]],  # t2（本步刚写入）
    ])
    v = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[3.0, 1.0], [1.0, 1.0]],
    ])
    scale = 1 / math.sqrt(2)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    probs = torch.softmax(scores, dim=-1)
    out = attend(q, k, v, scale, context_len=2)
    print("== 手算例子 ==")
    for h in range(2):
        print(f"head {h}: 分数 {[round(x, 4) for x in scores[h, 0].tolist()]}"
              f"  权重 {[round(x, 4) for x in probs[h, 0].tolist()]}"
              f"  输出 {[round(x, 4) for x in out[0, h].tolist()]}")


# ---------- 全文的例子：5 个请求、7 个本步 token 的元数据，以及 R1 逐页读 ----------

def batch_example():
    block_size = 4
    # （名字，已算过几个，本步几个，占的块）；decode 的请求在前，prefill 的 R0 在后
    reqs = [("R1", 6, 1, [3, 1]), ("R2", 3, 1, [4]), ("R3", 4, 1, [5, 6]), ("R4", 1, 1, [7]),
            ("R0", 0, 3, [2])]
    query_start_loc = torch.tensor([0] + [r[2] for r in reqs]).cumsum(0)
    seq_lens = torch.tensor([r[1] + r[2] for r in reqs])
    block_table = torch.tensor([r[3] + [0] * (2 - len(r[3])) for r in reqs])
    positions = torch.cat([torch.arange(c, c + n) for _, c, n, _ in reqs])
    slot_mapping = compute_slot_mapping(block_table, query_start_loc, positions, block_size)
    pages = (seq_lens + block_size - 1) // block_size
    print("== 5 个请求、7 个 token ==")
    print("query_start_loc =", query_start_loc.tolist())
    print("seq_lens        =", seq_lens.tolist())
    print("block_table     =", block_table.tolist())
    print("slot_mapping    =", slot_mapping.tolist())
    # FlashInfer 要的压缩行格式
    print("paged_kv_indptr        =", [0] + pages.cumsum(0).tolist())
    print("paged_kv_indices       =", [b for r in reqs for b in r[3]])
    print("paged_kv_last_page_len =", ((seq_lens - 1) % block_size + 1).tolist())


def online_softmax_example():
    """R1 的 7 个 token 分两页读，边读边更新 m、l、acc。1 个 head、head_dim 2。"""
    q = torch.tensor([1.0, 1.0])
    k = torch.tensor([[1.0, 0], [0, 1], [2, 0], [1, 1], [0, 2], [3, 0], [1, 0]])
    v = torch.tensor([[1.0, 0], [0, 1], [1, 1], [2, 0], [0, 2], [1, 0], [0, 1]])
    scale = 1 / math.sqrt(2)
    m, l, acc = torch.tensor(float("-inf")), torch.tensor(0.0), torch.zeros(2)
    print("== R1 逐页读 ==")
    for page in range(2):
        s = (k[page * 4:page * 4 + 4] @ q) * scale
        m_new = torch.maximum(m, s.max())
        alpha = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        l = l * alpha + p.sum()
        acc = acc * alpha + p @ v[page * 4:page * 4 + 4]
        m = m_new
        r4 = lambda x: [round(e, 4) for e in x.flatten().tolist()]
        print(f"第 {page} 页: 分数 {r4(s)} alpha {alpha:.4f} p {r4(p)} -> m {m:.4f} l {l:.4f} acc {r4(acc)}")
    whole = torch.softmax((k @ q) * scale, dim=0) @ v
    print("acc / l =", [round(x, 4) for x in (acc / l).tolist()],
          " 一次算完 =", [round(x, 4) for x in whole.tolist()])


# ---------- 驱动：一个最小的「调度器 + 每步前向」 ----------

def main():
    torch.manual_seed(0)
    hand_example()
    batch_example()
    online_softmax_example()

    num_blocks, block_size = 9, 4
    num_q_heads, num_kv_heads, head_dim = 4, 2, 8
    scale = 1 / math.sqrt(head_dim)
    key_cache, value_cache = alloc_kv_cache(num_blocks, block_size, num_kv_heads, head_dim)

    # 调度器的状态：每个请求一行块号（0 表示还没分到）、已经算过多少个 token
    block_table = torch.zeros((5, 3), dtype=torch.long)
    num_computed = [0] * 5
    history = [([], []) for _ in range(5)]  # 对照用：每个请求连续存放的 K、V

    def step(name, reqs, query_lens, pad_to=None):
        # 1. 调度器给出这一步的元数据
        positions = torch.cat([
            torch.arange(num_computed[r], num_computed[r] + n)
            for r, n in zip(reqs, query_lens)
        ])
        query_start_loc = torch.tensor([0] + query_lens).cumsum(0)
        seq_lens = torch.tensor([num_computed[r] + n for r, n in zip(reqs, query_lens)])
        table = block_table[reqs]
        slot_mapping = compute_slot_mapping(table, query_start_loc, positions, block_size)

        # 2. 模型算出本步的 q、k、v；为 CUDA Graph 补齐时行数比真实 token 多
        num_tokens = positions.shape[0]
        rows = pad_to or num_tokens
        query = torch.zeros(rows, num_q_heads, head_dim)
        key = torch.zeros(rows, num_kv_heads, head_dim)
        value = torch.zeros(rows, num_kv_heads, head_dim)
        query[:num_tokens] = torch.randn(num_tokens, num_q_heads, head_dim)
        key[:num_tokens] = torch.randn(num_tokens, num_kv_heads, head_dim)
        value[:num_tokens] = torch.randn(num_tokens, num_kv_heads, head_dim)

        # 3. 先写 KV，再算 attention
        write_kv(key_cache, value_cache, key, value, slot_mapping)
        out = paged_attention(query, key_cache, value_cache, table, query_start_loc,
                              seq_lens, scale)

        # 4. 对照：把本步的 K、V 接到各请求连续的历史后面，再算一遍
        max_diff = 0.0
        for i, (r, n) in enumerate(zip(reqs, query_lens)):
            start = int(query_start_loc[i])
            history[r][0].append(key[start:start + n])
            history[r][1].append(value[start:start + n])
            ref = reference_attention(
                query[start:start + n], torch.cat(history[r][0]), torch.cat(history[r][1]),
                scale, context_len=num_computed[r],
            )
            max_diff = max(max_diff, (out[start:start + n] - ref).abs().max().item())
            num_computed[r] += n
        print(f"{name}: slot_mapping={slot_mapping.tolist()} "
              f"seq_lens={seq_lens.tolist()} 最大误差={max_diff:.2e}")
        assert max_diff < 1e-5

    print("== 分页 attention 对照 ==")
    block_table[1, :2] = torch.tensor([3, 1])  # R1：6 个 token，要 2 块
    block_table[2, 0], block_table[3, 0], block_table[4, 0] = 4, 5, 7
    step("prefill R1–R4", reqs=[1, 2, 3, 4], query_lens=[6, 3, 4, 1])
    # 全文的例子：R1–R4 各 decode 1 个 token，R0 刚进来、prefill 3 个；decode 的排在前面
    block_table[3, 1] = 6                      # R3 的第 5 个 token 要新块
    block_table[0, 0] = 2                      # 新请求 R0
    step("混合：R1–R4 decode + R0 prefill", reqs=[1, 2, 3, 4, 0], query_lens=[1, 1, 1, 1, 3])
    block_table[2, 1] = 8                      # R2 的第 5 个 token 要新块
    step("decode（5 行补齐到 8 行）", reqs=[1, 2, 3, 4, 0], query_lens=[1] * 5, pad_to=8)


if __name__ == "__main__":
    main()
