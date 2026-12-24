"""一个混合 batch 的 Mamba2 元数据：哪些请求 decode、哪些 prefill，状态槽位，块（chunk）边界。

依赖：只用 torch。运行：python mamba_metadata.py

切块规则照 vLLM v0.35.0 的 BaseMambaAttentionMetadataBuilder._compute_chunk_metadata
（vllm/v1/attention/backends/mamba_attn.py）：
  1. 一个块只装一个请求的 token；
  2. 块边界落在请求自己的绝对位置的 chunk_size 整数倍上，
     所以 chunked prefill 怎么切这个请求，都不影响块的划分。
"""

import torch


def compute_chunk_metadata(chunk_size, num_computed, query_start_loc_p):
    cu_chunk_seqlen, seq_idx, last_chunk_indices = [], [], []
    pos = 0
    for r in range(len(num_computed)):
        computed = num_computed[r]
        new = query_start_loc_p[r + 1] - query_start_loc_p[r]
        if computed % chunk_size != 0:                       # 先把上一个块补满
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(-(-computed // chunk_size) * chunk_size - computed, new)
            pos += n
            new -= n
        for _ in range(-(-new // chunk_size)):
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(chunk_size, new)
            pos += n
            new -= n
        last_chunk_indices.append(len(cu_chunk_seqlen) - 1)
    cu_chunk_seqlen.append(pos)
    return cu_chunk_seqlen, seq_idx, last_chunk_indices


def build(names, query_lens, seq_lens, slots, chunk_size):
    query_lens, seq_lens = torch.tensor(query_lens), torch.tensor(seq_lens)
    block_table = torch.tensor(slots)[:, None]       # 不开 prefix caching：每请求 1 列 = 状态槽位
    num_decodes = int((query_lens == 1).sum())
    query_start_loc = torch.cat([torch.zeros(1, dtype=torch.long), query_lens.cumsum(0)])
    num_decode_tokens = int(query_start_loc[num_decodes])
    state_d, state_p = torch.split(block_table, [num_decodes, len(names) - num_decodes])
    query_start_loc_p = query_start_loc[num_decodes:] - num_decode_tokens
    num_computed = (seq_lens - query_lens)[num_decodes:]
    print("query_start_loc       ", query_start_loc.tolist())
    print("num_decodes / tokens  ", num_decodes, num_decode_tokens)
    print("state_indices_tensor_d", state_d.tolist())
    print("state_indices_tensor_p", state_p[:, 0].tolist())
    print("query_start_loc_p     ", query_start_loc_p.tolist())
    print("has_initial_states_p  ", (num_computed > 0).tolist())
    cu, seq_idx, last = compute_chunk_metadata(chunk_size, num_computed.tolist(),
                                               query_start_loc_p.tolist())
    print("cu_chunk_seqlen_p     ", cu)
    print("seq_idx_p             ", seq_idx)
    print("last_chunk_indices_p  ", last)


names, slots = ["R1", "R2", "R3", "R4", "R0"], [3, 4, 5, 7, 2]   # decode 在前、prefill 在后
print("第 n 步：R0 算 prompt 的前 3 个 token")
build(names, [1, 1, 1, 1, 3], [7, 4, 5, 2, 3], slots, chunk_size=4)
print("第 n + 1 步：R0 接着算后 7 个（它的 prompt 一共 10 个）")
build(names, [1, 1, 1, 1, 7], [8, 5, 6, 3, 10], slots, chunk_size=4)
