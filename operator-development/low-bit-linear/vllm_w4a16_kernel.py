"""把 triton_w4a16.py 的最小 kernel 接进 vLLM v0.35.0：注册成算子、写包装类、登记进候选表。

要装 vLLM v0.35.0 和 Triton，并有 NVIDIA GPU。做成 vLLM 插件用：在自己的 pyproject.toml 里写

    [project.entry-points."vllm.general_plugins"]
    lab_w4a16 = "vllm_w4a16_kernel:register"
"""
import torch

from triton_w4a16 import w4a16_triton
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.parameter import permute_param_layout_
from vllm.platforms import PlatformEnum, current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

BLOCK_K = 32


def _gemm(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    return w4a16_triton(x, qweight, scales, group_size, BLOCK_K=BLOCK_K)


def _gemm_fake(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], qweight.shape[1])


direct_register_custom_op(op_name="lab_w4a16_gemm", op_func=_gemm, fake_impl=_gemm_fake)


class LabW4A16LinearKernel(MPLinearKernel):
    @classmethod
    def get_min_capability(cls) -> int:
        return 0                                             # Triton 自己编译到当前 GPU

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA"
        if c.zero_points or c.weight_type != scalar_types.uint4b8:
            return False, f"only symmetric uint4b8 weights, got {c.weight_type}"
        if c.act_type != torch.float16:
            return False, f"only float16 activations, got {c.act_type}"
        K = c.partition_weight_shape[0]
        group_size = K if c.group_size == -1 else c.group_size
        if group_size % BLOCK_K != 0:
            return False, f"group size {group_size} is not a multiple of {BLOCK_K}"
        if K % group_size != 0:
            return False, f"input size {K} is not a multiple of group size {group_size}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        def to_layout_a(x):                                  # [K // 8, N]
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            x.data = x.data.contiguous()
            return x

        def to_group_rows(x):                                # [K // group_size, N]
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = x.data.contiguous()
            return x

        self._transform_param(layer, self.w_q_name, to_layout_a)
        self._transform_param(layer, self.w_s_name, to_group_rows)
        self._retire_unused_zp(layer)

    def apply_weights(self, layer, x, bias=None) -> torch.Tensor:
        K, N = self.config.partition_weight_shape
        group_size = K if self.config.group_size == -1 else self.config.group_size
        w_q, w_s, _ = self._get_weight_params(layer)
        x_2d = x.reshape(-1, K).contiguous()                 # 输入可能是 [batch, seq, K]
        y = torch.ops.vllm.lab_w4a16_gemm(x_2d, w_q, w_s, group_size)
        if bias is not None:
            y.add_(bias)
        return y.reshape(*x.shape[:-1], N)


def register() -> None:
    from vllm.model_executor.kernels.linear import register_linear_kernel

    register_linear_kernel(LabW4A16LinearKernel, PlatformEnum.CUDA, "mp")
