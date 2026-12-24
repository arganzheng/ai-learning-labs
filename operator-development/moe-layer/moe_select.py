"""构造时选专家实现：把 vLLM v0.35.0 里 FP8 分块格式的选择过程缩成一个能在 CPU 上跑的小模型。

对应文章《算子开发（08）：MoE 层（下）》第三、四章。只用标准库：python moe_select.py

照源码抄的是两样东西：
  priority()  ←→ oracle/fp8.py 的 _get_priority_backends（只留 CUDA 上轮得到的后端）
  CANDIDATES  ←→ 各专家类的 _supports_current_device / _supports_quant_scheme /
                 _supports_parallel_config / activation_format（只写 FP8 分块这一对量化键的结果）
没有做的：激活函数、路由方式、LoRA 等在这个例子里都会通过的检查。
假定 FlashInfer、DeepGEMM、Humming 都装好、能用。没有真的调用 vLLM，也不需要显卡。
"""

from __future__ import annotations

from dataclasses import dataclass

STANDARD, PADDED, BATCHED = "standard", "padded_standard", "batched_experts"


@dataclass
class Deploy:
    name: str
    cc: int                  # compute capability：H100 是 90，B200 是 100
    ep_size: int = 1         # 专家分在几张卡上
    all2all: str | None = None  # 跨卡通信方式，None 是不用
    fmt: str = STANDARD      # 这一层的激活格式，由通信方式决定


ANY = lambda d: True  # noqa: E731
gemm = lambda want: lambda d: want == ("grouped_contiguous" if d.ep_size > 1 else "indexed")  # noqa: E731


@dataclass
class Experts:
    name: str
    device: object = ANY     # 平台和 GPU 型号
    quant: object = ANY      # 收不收 FP8 分块
    parallel: object = ANY   # 收不收这种并行和通信方式
    fmt: str = PADDED        # 能吃的激活格式
    extra: object = ANY      # 类自己加的检查，排在最前面

    def is_supported(self, d):
        if not self.extra(d):
            return False, "preferred gemm type"
        if not self.device(d):
            return False, "current device"
        if not self.quant(d):
            return False, "quantization scheme"
        if not self.parallel(d):
            return False, "parallel config"
        # PaddedStandard 的 kernel 也能吃 Standard；BatchedExperts 只和自己兼容
        if not (self.fmt == d.fmt or (self.fmt == PADDED and d.fmt == STANDARD)):
            return False, "%s activation format" % d.fmt
        return True, None


CANDIDATES = {
    "AITER": [Experts("AiterExperts", device=lambda d: False)],  # 只认 AMD
    "FLASHINFER_TRTLLM": [
        Experts("TrtLlmFp8ExpertsMonolithic", device=lambda d: d.cc == 100,
                parallel=lambda d: d.all2all in (None, "allgather_reducescatter"), fmt=STANDARD),
        Experts("TrtLlmFp8ExpertsModular", device=lambda d: d.cc == 100,
                parallel=lambda d: d.all2all in (None, "allgather_reducescatter", "deepep_v2",
                                                 "flashinfer_nvlink_one_sided",
                                                 "flashinfer_nvlink_two_sided")),
    ],
    "FLASHINFER_CUTLASS": [Experts("FlashInferExperts", quant=lambda d: d.cc == 90, fmt=STANDARD)],
    "DEEPGEMM": [Experts("TritonOrDeepGemmExperts")],
    "TRITON": [Experts("TritonExperts")],
    "MARLIN": [Experts("MarlinExperts", parallel=lambda d: d.all2all != "flashinfer_nvlink_two_sided",
                       fmt=STANDARD)],
    "HUMMING": [
        Experts("BatchedHummingGroupedExperts", fmt=BATCHED, extra=gemm("grouped_masked")),
        Experts("HummingGroupedExperts", extra=gemm("grouped_contiguous")),
        Experts("HummingIndexedExperts", extra=gemm("indexed")),
    ],
    "BATCHED_DEEPGEMM": [Experts("BatchedDeepGemmExperts", fmt=BATCHED)],
    "BATCHED_TRITON": [Experts("BatchedTritonExperts", fmt=BATCHED)],
}


def priority(d):
    order = list(CANDIDATES)
    if d.cc == 90:
        order.remove("HUMMING")                              # 9.0 上 Humming 排到 Marlin 前面
        order.insert(order.index("MARLIN"), "HUMMING")
        first = "FLASHINFER_CUTLASS" if d.ep_size > 1 else "TRITON"
        order.insert(0, order.pop(order.index(first)))       # 9.0 + FP8 分块：看有没有专家并行
    return order


def select(d):
    rejected = []
    for backend in priority(d):
        for experts in CANDIDATES[backend]:
            ok, reason = experts.is_supported(d)
            if ok:
                return experts.name, rejected
            rejected.append((experts.name, reason))
    raise NotImplementedError("No FP8 MoE backend supports the deployment configuration.")


DEPLOYS = [
    Deploy("H100 × 2，张量并行", 90),
    Deploy("H100 × 2，加专家并行", 90, ep_size=2),
    Deploy("H100 × 2，专家并行 + DeepEP low-latency", 90, 2, "deepep_low_latency", BATCHED),
    Deploy("B200 × 2，张量并行", 100),
    Deploy("B200 × 2，专家并行 + NVLink one-sided", 100, 2, "flashinfer_nvlink_one_sided"),
    Deploy("B200 × 2，专家并行 + DeepEP high-throughput", 100, 2, "deepep_high_throughput"),
]

if __name__ == "__main__":
    for deploy in DEPLOYS:
        chosen, rejected = select(deploy)
        print("%s → %s" % (deploy.name, chosen))
        for name, reason in rejected:
            print("    拒绝 %-29s %s" % (name, reason))
