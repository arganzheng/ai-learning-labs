"""把 MoE 层拆成几段再拼起来：照 vLLM modular_kernel.py 的分法写的 CPU 小模型。

对应文章《算子开发（07）：MoE 层（上）》第七章、《算子开发（08）：MoE 层（下）》第五章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库；与 moe_min.py 放在同一目录（要 import 它）。
运行：在本目录下 python moe_modular.py（无参数；固定了种子，重跑输出不变）

段的划分与 vLLM 对应：
  PrepareFinalize        ←→ FusedMoEPrepareAndFinalizeModular（prepare / finalize）
  Experts                ←→ FusedMoEExpertsModular（apply、能力声明）
  WeightAndReduce        ←→ TopKWeightAndReduce
  MoEKernel              ←→ FusedMoEKernel（检查激活格式后把两段拼起来）
  select_experts         ←→ oracle 的 try_backend 循环
  tuned_block_m          ←→ try_get_optimal_moe_config（按 token 数取最近的键）
"""

from enum import Enum

import torch

from moe_min import expert_ffn, moe_naive, moe_sorted, route


class ActivationFormat(Enum):
    STANDARD = "standard"  # (num_tokens, hidden)
    BATCHED = "batched_experts"  # (num_experts, max_tokens_per_expert, hidden)


# ---------------------------------------------------------------- 加权与求和
class ReduceNoOp:
    """专家段已经乘过权重、求过和，finalize 只要把结果放进 output。"""

    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.copy_(expert_out)


class ReduceContiguous:
    """专家段输出 (M, top_k, K)，没乘权重。"""

    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.copy_((expert_out * topk_weights.unsqueeze(-1)).sum(dim=1))


class ReduceBatched:
    """专家段输出 (E, T, K)：专家 e 的第 j 行是它收到的第 j 个 token。"""

    def apply(self, output, expert_out, topk_weights, topk_ids):
        output.zero_()
        for e in range(expert_out.shape[0]):
            hit = topk_ids == e  # (M, top_k)
            tokens = hit.any(dim=1).nonzero().flatten()  # 按 token 序，与 prepare 一致
            weight = (hit * topk_weights).sum(dim=1)[tokens]
            output[tokens] += expert_out[e, : tokens.numel()] * weight.unsqueeze(-1)


class ReduceDelegate:
    """专家段不做加权求和，也不指定做法，由 prepare/finalize 段决定。"""


# ---------------------------------------------------------------- prepare / finalize
class NoEPPrepareFinalize:
    """单卡：不搬数据，激活保持 (M, K)。"""

    activation_format = ActivationFormat.STANDARD

    def prepare(self, x, topk_weights, topk_ids, num_experts):
        return x, None

    def finalize(self, output, expert_out, topk_weights, topk_ids, reduce_impl):
        if isinstance(reduce_impl, ReduceDelegate):
            reduce_impl = ReduceContiguous()
        reduce_impl.apply(output, expert_out, topk_weights, topk_ids)


class BatchedPrepareFinalize:
    """把 token 按专家装进 (E, T, K) 的格子：跨卡的 low-latency 通信收到的就是这种形状。"""

    activation_format = ActivationFormat.BATCHED

    def prepare(self, x, topk_weights, topk_ids, num_experts):
        M, K = x.shape
        hits = (topk_ids.unsqueeze(0) == torch.arange(num_experts).view(-1, 1, 1)).any(
            dim=2
        )  # (E, M)
        expert_num_tokens = hits.sum(dim=1)
        capacity = int(expert_num_tokens.max())
        batched = torch.zeros(num_experts, capacity, K, dtype=x.dtype)
        for e in range(num_experts):
            tokens = hits[e].nonzero().flatten()
            batched[e, : tokens.numel()] = x[tokens]
        return batched, expert_num_tokens

    def finalize(self, output, expert_out, topk_weights, topk_ids, reduce_impl):
        if isinstance(reduce_impl, ReduceDelegate):
            reduce_impl = ReduceBatched()
        reduce_impl.apply(output, expert_out, topk_weights, topk_ids)


# ---------------------------------------------------------------- 专家计算
class Experts:
    activation_format = ActivationFormat.STANDARD
    supported_weight_dtypes = (torch.float32,)
    supports_non_gated = True

    @classmethod
    def is_supported_config(cls, config, activation_format):
        """返回 (能不能做, 不能做的原因)。检查顺序固定，第一条不满足就返回。"""
        if config["weight_dtype"] not in cls.supported_weight_dtypes:
            return False, "kernel does not support weight dtype %s" % config["weight_dtype"]
        if not config["gated"] and not cls.supports_non_gated:
            return False, "kernel does not support no act_and_mul MLP layer"
        if cls.activation_format != activation_format:
            return False, "kernel does not support %s activation format" % activation_format.value
        return True, None

    def __init__(self, gated):
        self.gated = gated

    def finalize_weight_and_reduce_impl(self):
        raise NotImplementedError

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        raise NotImplementedError


class SortedExperts(Experts):
    """排序 → 分段矩阵乘 → 还原并加权求和，全在专家段里做完。"""

    def finalize_weight_and_reduce_impl(self):
        return ReduceNoOp()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        output.copy_(moe_sorted(a, w1, w2, topk_weights, topk_ids, self.gated))


class MaskedExperts(Experts):
    """逐专家掩码，只输出 (M, top_k, K)，加权求和留给 finalize。只做门控 FFN。"""

    supports_non_gated = False

    def finalize_weight_and_reduce_impl(self):
        return ReduceDelegate()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        M, top_k = topk_ids.shape
        a_rep = a.repeat_interleave(top_k, dim=0)
        flat_ids = topk_ids.reshape(-1)
        out = output.view(M * top_k, -1)
        for e in range(w1.shape[0]):
            mask = flat_ids == e
            if mask.any():
                out[mask] = expert_ffn(a_rep[mask], w1[e], w2[e], self.gated)


class BatchedExperts(Experts):
    """输入 (E, T, K)：专家 e 只算自己那一格里前 expert_num_tokens[e] 行。"""

    activation_format = ActivationFormat.BATCHED

    def finalize_weight_and_reduce_impl(self):
        return ReduceDelegate()

    def apply(self, output, a, w1, w2, topk_weights, topk_ids, expert_num_tokens):
        output.zero_()
        for e in range(w1.shape[0]):
            n = int(expert_num_tokens[e])
            if n:
                output[e, :n] = expert_ffn(a[e, :n], w1[e], w2[e], self.gated)


# ---------------------------------------------------------------- 拼装
class MoEKernel:
    def __init__(self, prepare_finalize, experts):
        if experts.activation_format != prepare_finalize.activation_format:
            raise ValueError(
                "%s expects %s activations but the selected prepare/finalize uses %s"
                % (
                    type(experts).__name__,
                    experts.activation_format.value,
                    prepare_finalize.activation_format.value,
                )
            )
        self.prepare_finalize = prepare_finalize
        self.experts = experts

    def apply(self, x, w1, w2, topk_weights, topk_ids):
        M, K = x.shape
        E, top_k = w1.shape[0], topk_ids.shape[1]
        output = torch.empty(M, K, dtype=x.dtype)

        a, expert_num_tokens = self.prepare_finalize.prepare(x, topk_weights, topk_ids, E)

        reduce_impl = self.experts.finalize_weight_and_reduce_impl()
        if a.dim() == 3:
            expert_out = torch.empty(E, a.shape[1], K, dtype=x.dtype)
        elif isinstance(reduce_impl, ReduceNoOp):
            expert_out = torch.empty(M, K, dtype=x.dtype)
        else:
            expert_out = torch.empty(M, top_k, K, dtype=x.dtype)
        self.experts.apply(expert_out, a, w1, w2, topk_weights, topk_ids, expert_num_tokens)

        self.prepare_finalize.finalize(output, expert_out, topk_weights, topk_ids, reduce_impl)
        return output


# ---------------------------------------------------------------- 构造时：选专家实现
def select_experts(candidates, config, activation_format):
    """按顺序问每个候选，第一个支持的胜出；全被拒时把理由一起报出来。"""
    rejected = []
    for cls in candidates:
        supported, reason = cls.is_supported_config(config, activation_format)
        if supported:
            return cls, rejected
        rejected.append((cls.__name__, reason))
    raise NotImplementedError(
        "No MoE backend supports the deployment configuration: "
        + "; ".join("%s: %s" % item for item in rejected)
    )


# ---------------------------------------------------------------- 每步：按 token 数查分块参数
# vLLM v0.35.0 的 configs/E=512,N=256,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8,block_shape=[128,128].json
# 的全部 18 个键：Qwen3-Next-80B-A3B 的 FP8 版，两张 H100 张量并行（中间维 512 切成每张卡 256）
# fmt: off
TUNED = {
    1: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 5},
    2: {"BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
    4: {"BLOCK_SIZE_M": 8, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
    8: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    16: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 3},
    24: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    32: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 2},
    48: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    64: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    96: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    128: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    256: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    512: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    1024: {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    1536: {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
    2048: {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 16, "num_warps": 4, "num_stages": 4},
    3072: {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 4},
    4096: {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 4},
}
# fmt: on


def tuned_block_m(num_tokens, tuned=TUNED):
    """try_get_optimal_moe_config 的查表：取最近的键。返回 (键, BLOCK_SIZE_M)。"""
    key = min(tuned, key=lambda m: abs(m - num_tokens))
    return key, tuned[key]["BLOCK_SIZE_M"]


def default_block_m(num_tokens):
    """没有调优文件时 get_default_config 对 FP8 分块格式给的值。"""
    return 16 if num_tokens <= 64 else 64


def padded_rows(rows_per_expert, block_m):
    """每个专家的行数向上补齐到 block_m 的整数倍，一共占几行。"""
    return sum(-(-n // block_m) * block_m for n in rows_per_expert)


def skips_sorting(num_tokens, top_k, num_experts):
    """naive_block_assignment 里和 token 数有关的那一条。"""
    return num_tokens * top_k * 4 <= num_experts


def main():
    torch.manual_seed(0)
    M, E, top_k, K, N = 48, 8, 2, 32, 48
    x = torch.randn(M, K)
    w1 = torch.randn(E, 2 * N, K) / K**0.5
    w2 = torch.randn(E, K, N) / N**0.5
    topk_weights, topk_ids = route(torch.randn(M, E), top_k)
    reference = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=True)

    print("== 1. 三种拼法都和参考实现一致 ==")
    combos = [
        (NoEPPrepareFinalize, SortedExperts),
        (NoEPPrepareFinalize, MaskedExperts),
        (BatchedPrepareFinalize, BatchedExperts),
    ]
    for pf_cls, experts_cls in combos:
        kernel = MoEKernel(pf_cls(), experts_cls(gated=True))
        out = kernel.apply(x, w1, w2, topk_weights, topk_ids)
        diff = (out - reference).abs().max().item()
        print("%-24s + %-15s 最大差 = %.2e" % (pf_cls.__name__, experts_cls.__name__, diff))
        torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)

    print("== 2. 格式对不上的拼法在构造时被拒 ==")
    try:
        MoEKernel(NoEPPrepareFinalize(), BatchedExperts(gated=True))
    except ValueError as err:
        print("ValueError:", err)

    print("== 3. 构造时选专家实现 ==")
    candidates = [MaskedExperts, BatchedExperts, SortedExperts]
    config = {"weight_dtype": torch.float32, "gated": False}
    chosen, rejected = select_experts(candidates, config, ActivationFormat.STANDARD)
    print("选中:", chosen.__name__)
    for name, reason in rejected:
        print("  拒绝 %s: %s" % (name, reason))
    try:
        select_experts(candidates, {"weight_dtype": torch.int8, "gated": True}, ActivationFormat.STANDARD)
    except NotImplementedError as err:
        print("NotImplementedError:", err)

    print("== 4. 每步按 token 数查分块参数 ==")
    for num_tokens in (7, 300, 1024, 5000):
        key, tuned_m = tuned_block_m(num_tokens)
        print("M = %4d：调优文件取键 %4d，BLOCK_SIZE_M = %2d；没有文件时默认 %2d"
              % (num_tokens, key, tuned_m, default_block_m(num_tokens)))

    print("== 5. 14 行有效数据，块取多大就补到多少行 ==")
    for block_m in (4, 16, 64, 128):
        total = padded_rows([5, 2, 4, 3], block_m)
        print("块 %3d：%3d 行，有效 %d%%" % (block_m, total, round(1400 / total)))

    print("== 6. 要不要排序 ==")
    for name, top_k, num_experts in (("手算例子", 2, 4), ("Qwen3-Next", 10, 512)):
        for num_tokens in (7, 13):
            print("%s，M = %2d：%d 行，%d 个专家 → %s"
                  % (name, num_tokens, num_tokens * top_k, num_experts,
                     "不排序" if skips_sorting(num_tokens, top_k, num_experts) else "排序"))


if __name__ == "__main__":
    main()
