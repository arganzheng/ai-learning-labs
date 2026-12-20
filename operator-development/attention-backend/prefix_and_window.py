"""prefix caching 命中、滑动窗口释放旧块时，attention 算子看到的元数据与读法。

依赖：PyTorch 2.1 及以上（CPU 即可，在 PyTorch 2.2.2 上跑过）；同目录的 paged_attention.py。
运行：python prefix_and_window.py（一两秒；随机种子固定为 0，重跑输出不变）
输出：
  1. prefix caching：请求 B 的前 8 个 token 命中请求 A 的两块，本步只算 2 个 token；
     打印 B 的元数据，并和「B 整段 10 个 token 从头 prefill」的最后两行对照；
  2. 滑动窗口（窗口 4）：窗口外的块在块表里换成 0 号块，0 号块里放着无关的数；
     按窗口读的结果和连续历史上的参考一致，不按窗口读的结果是错的。

对应文章：《算子开发（05）：attention 后端与 KV cache》第六章「滑动窗口与 prefix caching：后端看到的输入怎样变」。
"""

import math

import torch

from paged_attention import (
    alloc_kv_cache,
    attend,
    compute_slot_mapping,
    paged_attention,
    write_kv,
)

BLOCK, HQ, HKV, D = 4, 4, 2, 8
SCALE = 1 / math.sqrt(D)


def prefix_caching():
    torch.manual_seed(0)
    k_cache, v_cache = alloc_kv_cache(8, BLOCK, HKV, D)
    # 请求 A：10 个 token 的 prompt，整段 prefill，占块 3、1、5
    a_k, a_v = torch.randn(10, HKV, D), torch.randn(10, HKV, D)
    a_q = torch.randn(10, HQ, D)
    table_a = torch.tensor([[3, 1, 5]])
    slots_a = compute_slot_mapping(table_a, torch.tensor([0, 10]), torch.arange(10), BLOCK)
    write_kv(k_cache, v_cache, a_k, a_v, slots_a)
    paged_attention(a_q, k_cache, v_cache, table_a, torch.tensor([0, 10]),
                    torch.tensor([10]), SCALE)

    # 请求 B：前 8 个 token 和 A 相同（同样的 token、同样的位置，K、V 也相同），后 2 个不同。
    # 命中整块 3、1（8 个 token），再给它一块新的 6；本步只排位置 8、9 两个 token。
    b_k = torch.cat([a_k[:8], torch.randn(2, HKV, D)])
    b_v = torch.cat([a_v[:8], torch.randn(2, HKV, D)])
    b_q = torch.cat([a_q[:8], torch.randn(2, HQ, D)])
    table_b = torch.tensor([[3, 1, 6]])
    query_start_loc = torch.tensor([0, 2])
    seq_lens = torch.tensor([10])
    positions = torch.tensor([8, 9])
    slots_b = compute_slot_mapping(table_b, query_start_loc, positions, BLOCK)
    write_kv(k_cache, v_cache, b_k[8:], b_v[8:], slots_b)
    out = paged_attention(b_q[8:], k_cache, v_cache, table_b, query_start_loc,
                          seq_lens, SCALE)
    print(f"B 的元数据: block_table={table_b.tolist()} query_start_loc={query_start_loc.tolist()}"
          f" seq_lens={seq_lens.tolist()}")
    print(f"           slot_mapping={slots_b.tolist()} context_len={int(seq_lens[0]) - 2}")
    # 对照：B 不命中、10 个 token 整段 prefill，取最后两行
    ref = attend(b_q, b_k, b_v, SCALE, context_len=0)[8:]
    print(f"命中后只算 2 行 与 整段 prefill 的最后 2 行: 最大误差={(out - ref).abs().max().item():.2e}")


def gather_window(cache, block_ids, start, seq_len):
    """取位置 start..seq_len-1：从 start 所在的块开始读，前面的块一个都不碰。"""
    first_block = start // BLOCK
    last_block = (seq_len + BLOCK - 1) // BLOCK
    pages = cache[block_ids[first_block:last_block]]
    flat = pages.reshape(-1, *cache.shape[2:])
    return flat[start - first_block * BLOCK: seq_len - first_block * BLOCK]


def windowed_paged_attention(q, k_cache, v_cache, block_ids, seq_len, window):
    """decode 一个 token（位置 seq_len - 1），只看最后 window 个位置。"""
    start = max(seq_len - window, 0)               # 窗口里最早的位置
    k = gather_window(k_cache, block_ids, start, seq_len)
    v = gather_window(v_cache, block_ids, start, seq_len)
    return attend(q, k, v, SCALE, context_len=k.shape[0] - 1)


def sliding_window():
    torch.manual_seed(1)
    window = 4
    k_cache, v_cache = alloc_kv_cache(8, BLOCK, HKV, D)
    k_all, v_all = torch.randn(11, HKV, D), torch.randn(11, HKV, D)
    q = torch.randn(1, HQ, D)                      # 位置 10 的 decode token
    # 位置 0..10 依次放在块 2、4、7 里
    slots = compute_slot_mapping(torch.tensor([[2, 4, 7]]), torch.tensor([0, 11]),
                                 torch.arange(11), BLOCK)
    write_kv(k_cache, v_cache, k_all, v_all, slots)
    # 已算 10 个 token 时，窗口外的是位置 0..10-(4-1)-1 = 0..6；块 2（位置 0..3）整块在外面，
    # 被释放，块表里换成 0 号块。0 号块里放一些无关的数。
    block_ids = torch.tensor([0, 4, 7])
    k_cache[0].fill_(100.0)
    v_cache[0].fill_(100.0)
    out_window = windowed_paged_attention(q, k_cache, v_cache, block_ids, 11, window)
    ref = attend(q, k_all[7:], v_all[7:], SCALE, context_len=3)   # 连续历史上只取位置 7..10
    out_full = paged_attention(q, k_cache, v_cache, block_ids.unsqueeze(0),
                               torch.tensor([0, 1]), torch.tensor([11]), SCALE)
    print(f"块表 {block_ids.tolist()}，窗口 {window}，本步位置 10，读位置 7..10")
    print(f"按窗口读（从块表第 1 列开始）: 最大误差={(out_window - ref).abs().max().item():.2e}")
    print(f"不按窗口读（整张块表）      : 最大误差={(out_full - ref).abs().max().item():.2e}")


if __name__ == "__main__":
    print("== prefix caching 命中 ==")
    prefix_caching()
    print("== 滑动窗口 ==")
    sliding_window()
