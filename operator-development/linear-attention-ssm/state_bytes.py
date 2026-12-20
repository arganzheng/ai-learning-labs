"""Qwen3-Next-80B-A3B：一个请求的 GDN 状态占多少字节，和 KV cache 比；混合模型的块大小。

依赖：只用 Python 标准库。运行：python state_bytes.py

模型维度取自 Qwen3-Next-80B-A3B 的配置（48 层，每 4 层一层 full attention；
GDN 层 16 个 key head、32 个 value head，head 维 128，卷积宽 4；
attention 层 2 个 KV head，head 维 256），全部按 bf16、TP = 1、不开投机解码。
公式照 vLLM v0.35.0：
  MambaStateShapeCalculator.gated_delta_net_state_shape（mamba_utils.py）
  MambaSpec.page_size_bytes（kv_cache_interface.py）
  Platform._align_hybrid_block_size（platforms/interface.py）
"""

from math import ceil

BF16 = 2
layers, full_interval = 48, 4
n_full = layers // full_interval            # 12 层 full attention
n_gdn = layers - n_full                     # 36 层 GDN
nk, nv, dk, dv, conv_k = 16, 32, 128, 128, 4
kv_heads, head_dim = 2, 256

# 一个 GDN 层的两份状态
conv_dim = dk * nk * 2 + dv * nv            # q、k、v 三段拼在一起过卷积
conv_shape = (conv_k - 1, conv_dim)         # 默认 SD 布局：[width-1, dim]
ssm_shape = (nv, dv, dk)                    # [value head, V, K]
conv_bytes = (conv_k - 1) * conv_dim * BF16
ssm_bytes = nv * dv * dk * BF16
page = conv_bytes + ssm_bytes
print(f"conv_state {conv_shape}: {conv_bytes:,} B")
print(f"ssm_state  {ssm_shape}: {ssm_bytes:,} B")
print(f"一个 GDN 层一个请求：{page:,} B = {page / 2**20:.3f} MiB")
print(f"36 层 GDN 一个请求：{n_gdn * page:,} B = {n_gdn * page / 2**20:.2f} MiB，与序列长度无关")

# 同样一个 attention 层每个 token 的 KV
kv_per_tok = 2 * kv_heads * head_dim * BF16
print(f"一个 attention 层每 token 的 KV：{kv_per_tok:,} B")
print(f"一个 GDN 层的状态 = 一个 attention 层 {page / kv_per_tok:.0f} 个 token 的 KV")
print()
print(f"{'上下文':>8} {'12 层 KV':>12} {'36 层 GDN 状态':>14} {'若 48 层全是 attention':>22}")
for ctx in (1024, 4096, 32768, 262144):
    kv12 = n_full * kv_per_tok * ctx
    kv48 = layers * kv_per_tok * ctx
    print(f"{ctx:>8} {kv12 / 2**20:>9.0f} MiB {n_gdn * page / 2**20:>11.1f} MiB {kv48 / 2**20:>19.0f} MiB")

# 混合模型的块大小：让 attention 的一页装得下一个 GDN 页（_align_hybrid_block_size）
default_block, kernel_min = 64, 16          # CacheConfig.DEFAULT_BLOCK_SIZE；FLASH_ATTN 是 MultipleOf(16)
align = max(kernel_min, default_block)
attn_block = align * ceil(page / (align * kv_per_tok))
padded = attn_block * kv_per_tok
print()
print(f"attention 块大小调到 {attn_block} 个 token，一页 {padded:,} B；"
      f"GDN 页补齐 {100 * (padded - page) / page:.2f}%")
