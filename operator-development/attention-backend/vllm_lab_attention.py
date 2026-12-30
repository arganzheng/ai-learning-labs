"""把 triton_paged_decode.py 的 decode kernel 接成 vLLM v0.35.0 的一个 attention 后端。

纯 decode 的步（每个请求本步 1 个 token）用自己的 kernel；有 prefill 的步交给 TRITON_ATTN。
两边读写同一块 KV cache，写入也用 TRITON_ATTN 的。

要装 vLLM v0.35.0 和 Triton，并有 NVIDIA GPU。做成 vLLM 插件用：在自己的 pyproject.toml 里写

    [project.entry-points."vllm.general_plugins"]
    lab_attention = "vllm_lab_attention:register"

再用 vllm serve <模型> --attention-backend LAB_ATTN 启动。
"""
from triton_paged_decode import paged_decode_triton
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)


class LabAttentionMetadataBuilder(TritonAttentionMetadataBuilder):
    # 先只声明自己的 kernel 保证得了的：纯 decode 的 batch 才整图重放
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE


class LabAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 选择器不检查这两项，只能在这里拦
        if self.alibi_slopes is not None or self.logits_soft_cap:
            raise ValueError("LAB_ATTN does not support ALiBi or logits soft cap")

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None or attn_metadata.max_query_len != 1:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output,
                                   output_scale, output_block_scale)
        # [B, H, N, 2D] -> 两个 [B, N, H, D] 的视图
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        num_reqs = attn_metadata.seq_lens.shape[0]       # 每个请求 1 行 query，后面是补齐
        paged_decode_triton(query[:num_reqs], key_cache, value_cache, attn_metadata.block_table,
                            attn_metadata.seq_lens, self.scale, out=output[:num_reqs])
        return output


class LabAttentionBackend(TritonAttentionBackend):
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "LAB_ATTN"

    @staticmethod
    def get_impl_cls():
        return LabAttentionImpl

    @staticmethod
    def get_builder_cls():
        return LabAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [16, 32, 64, 128, 256]                    # kernel 要求 2 的幂

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (32, 64, 128, 256)

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    # 父类支持、自己的 kernel 没实现的，逐项改回假
    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return False

    @classmethod
    def supports_rswa(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return False


def register() -> None:
    register_backend("LAB_ATTN", "vllm_lab_attention.LabAttentionBackend")
