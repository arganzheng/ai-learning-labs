"""新增一种专家实现：对照 vLLM v0.35.0 的 FusedMoEExpertsModular 写的两个类。

对应文章《算子开发（08）：MoE 层（下）》第七章。
  SortedTorchExperts   —— 用 PyTorch 原语算，自己做完加权求和；
  SortedTritonExperts  —— 换成 Triton 分组矩阵乘，加权求和留给 finalize。
没有装 vLLM 也能跑：装不上时用几个同名的替身，只为了把 apply 跑起来，和 moe_min.py 的 moe_naive 对拍。

依赖：torch；SortedTritonExperts 另要 triton>=3.8，没装就跳过。
运行：python sorted_experts.py
      没有显卡时跑 Triton 那一半：TRITON_INTERPRET=1 python sorted_experts.py（只验证数值）
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from moe_min import align_block_size, moe_naive, route

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

try:
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous,
        TopKWeightAndReduceNoOP,
    )
except ImportError:  # 替身：名字和 vLLM 一样
    mk = SimpleNamespace(
        FusedMoEExpertsModular=object,
        FusedMoEActivationFormat=SimpleNamespace(Standard="standard"),
    )
    MoEActivation = SimpleNamespace(SILU="silu")

    class TopKWeightAndReduceNoOP:
        def apply(self, output, fused_out, topk_weights, topk_ids):
            output.copy_(fused_out)

    class TopKWeightAndReduceContiguous:
        def apply(self, output, fused_out, topk_weights, topk_ids):
            output.copy_((fused_out * topk_weights.unsqueeze(-1)).sum(dim=1))

    def moe_align_block_size(topk_ids, block_size, num_experts, expert_map=None):
        """和 vLLM 一样：数组按最坏情况分配，真正用到多长写在第三个返回值里；-1 不参与。"""
        ids, experts, n = align_block_size(topk_ids.cpu(), block_size, num_experts)
        numel = topk_ids.numel()
        cap = numel + num_experts * (block_size - 1)
        if numel < num_experts:
            cap = min(numel * block_size, cap)
        blocks = -(-cap // block_size)
        pad = lambda v, size, fill: torch.tensor(v + [fill] * (size - len(v)),  # noqa: E731
                                                 dtype=torch.int32, device=topk_ids.device)
        return (pad(ids, max(cap, n), numel), pad(experts, blocks, -1),
                torch.tensor([n], dtype=torch.int32, device=topk_ids.device))


class SortedTorchExperts(mk.FusedMoEExpertsModular):
    # ---- 构造时：oracle 逐项询问 ----
    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device():
        return True

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation):
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config):
        return not moe_parallel_config.use_ep

    # ---- 每步 ----
    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
              expert_tokens_meta, apply_router_weight_on_input):
        M, top_k = topk_ids.shape
        E = w1.shape[0]
        flat_ids = topk_ids.reshape(-1).long()
        flat_ids = torch.where(flat_ids < 0, E, flat_ids)
        order = torch.argsort(flat_ids, stable=True)
        counts = torch.bincount(flat_ids, minlength=E + 1)
        bounds = [0] + torch.cumsum(counts, dim=0).tolist()
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)

        x_perm = hidden_states[order // top_k]
        y_perm = torch.zeros_like(x_perm)
        for e in range(E):
            lo, hi = bounds[e], bounds[e + 1]
            if hi > lo:
                gate, up = (x_perm[lo:hi] @ w1[e].T).chunk(2, dim=-1)
                y_perm[lo:hi] = (F.silu(gate) * up) @ w2[e].T

        y = y_perm[inv].view(M, top_k, -1)
        if not apply_router_weight_on_input:
            y = y * topk_weights.unsqueeze(-1).to(y.dtype)
        output.copy_(y.sum(dim=1))


if triton is not None:

    @triton.jit
    def grouped_gemm_kernel(a_ptr, w_ptr, c_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_padded_ptr,
                            num_valid, row_div, IN, OUT, stride_am, stride_w0, stride_w1, stride_cm,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m * BLOCK_M >= tl.load(num_padded_ptr):    # 数组按最坏情况分配，后面的块没有数据
            return
        e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        r = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
        row_mask = r < num_valid
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < OUT
        a_rows = r // row_div
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(IN, BLOCK_K)):
            offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = offs_k < IN
            a = tl.load(a_ptr + a_rows[:, None] * stride_am + offs_k[None, :],
                        mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(w_ptr + e * stride_w0 + offs_n[None, :] * stride_w1 + offs_k[:, None],
                        mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc += tl.dot(a, w)
        tl.store(c_ptr + r[:, None] * stride_cm + offs_n[None, :], acc,
                 mask=row_mask[:, None] & n_mask[None, :])

    class SortedTritonExperts(SortedTorchExperts):
        def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                             expert_tokens_meta, activation):
            return (M, topk, 2 * N), (M, topk, N), (M, topk, K)

        def finalize_weight_and_reduce_impl(self):
            return TopKWeightAndReduceContiguous()

        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                  global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                  expert_tokens_meta, apply_router_weight_on_input):
            M, top_k = topk_ids.shape
            E, two_n, K = w1.shape
            rows = M * top_k
            block_m = 16 if M <= 64 else 64
            ids, expert_ids, num_padded = moe_align_block_size(topk_ids, block_m, E)

            def gemm(a, w, c, row_div):
                grid = (expert_ids.numel(), triton.cdiv(w.shape[1], 64))
                grouped_gemm_kernel[grid](
                    a, w, c, ids, expert_ids, num_padded, rows, row_div, w.shape[2], w.shape[1],
                    a.stride(0), w.stride(0), w.stride(1), c.stride(0),
                    BLOCK_M=block_m, BLOCK_N=64, BLOCK_K=64)

            h = workspace13.view(rows, two_n)
            gemm(hidden_states, w1, h, top_k)
            act = workspace2.view(rows, two_n // 2)
            gate, up = h.chunk(2, dim=-1)
            torch.mul(F.silu(gate), up, out=act)
            output.zero_()                      # 补位行（专家编号 -1）没有 program 去写
            gemm(act, w2, output.view(rows, K), 1)


def run(cls, x, w1, w2, topk_weights, topk_ids):
    """照 FusedMoEKernelModularImpl 的顺序调一遍：问形状 → 分配 → apply → finalize。"""
    M, K = x.shape
    E, two_n, _ = w1.shape
    top_k = topk_ids.shape[1]
    experts = cls.__new__(cls)
    s13, s2, out_shape = experts.workspace_shapes(M, two_n // 2, K, top_k, E, E, None, MoEActivation.SILU)
    # vLLM 里 workspace13 和 fused_out 共用一块内存，这里照做；先填脏数据，漏写的行会露出来
    n13, n_out = torch.Size(s13).numel(), torch.Size(out_shape).numel()
    common = torch.full((max(1, n13, n_out),), 7.0, device=x.device)
    fused_out = common[:n_out].view(out_shape)
    experts.apply(output=fused_out, hidden_states=x, w1=w1, w2=w2, topk_weights=topk_weights,
                  topk_ids=topk_ids, activation=MoEActivation.SILU, global_num_experts=E,
                  expert_map=None, a1q_scale=None, a2_scale=None, workspace13=common[:n13].view(s13),
                  workspace2=torch.full(s2, 7.0, device=x.device), expert_tokens_meta=None,
                  apply_router_weight_on_input=False)
    output = torch.empty(M, K, device=x.device)
    experts.finalize_weight_and_reduce_impl().apply(output, fused_out, topk_weights, topk_ids)
    return output


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    M, E, top_k, K, N = 8, 4, 2, 32, 48
    x = torch.randn(M, K)
    w1 = torch.randn(E, 2 * N, K) / K**0.5
    w2 = torch.randn(E, K, N) / N**0.5
    topk_weights, topk_ids = route(torch.randn(M, E), top_k)
    topk_ids = topk_ids.int()
    reference = moe_naive(x, w1, w2, topk_weights, topk_ids, gated=True)
    topk_ids[7] = -1        # 7 个 token 补到 8 行：最后一行是补位
    reference[7] = 0.0
    args = [t.contiguous().to(device) for t in (x, w1, w2, topk_weights, topk_ids)]
    classes = [SortedTorchExperts] + ([SortedTritonExperts] if triton is not None else [])
    for cls in classes:
        out = run(cls, *args).cpu()
        print("%-20s 最大差 %.2e，补位行全是 0：%s"
              % (cls.__name__, (out - reference).abs().max().item(), bool((out[7] == 0).all())))
        torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-5)
    if triton is None:
        print("没有装 Triton，跳过 SortedTritonExperts")


if __name__ == "__main__":
    main()
