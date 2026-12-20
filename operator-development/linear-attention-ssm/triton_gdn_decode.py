"""最小的 GDN decode Triton kernel：按槽位读状态、走一步递推、原地写回。

依赖：torch、triton>=3.8（API 对照 Triton 3.8.0）。运行：

    python triton_gdn_decode.py                     # 有 NVIDIA / AMD GPU
    TRITON_INTERPRET=1 python triton_gdn_decode.py  # 没有 GPU：解释器在 CPU 上逐个 program 执行

一个 program 负责（一个请求，一个 value head，V 方向的一段 BV）：按 state_indices 找到
这个请求的状态槽位，把 [BV, BK] 的状态块读进寄存器，依次做衰减、delta 修正、外积更新、
读出，再写回同一个槽位。做法和 vLLM v0.35.0 的
fused_recurrent_gated_delta_rule_packed_decode_kernel 相同，去掉了门控计算、L2 归一化
和 q 的缩放（这里由调用方先算好）。

和 gated_delta_rule.py 的 recurrent（CPU 参考）对拍，覆盖：多个请求、GQA（2 个 key head、
4 个 value head）、空槽位（CUDA Graph 补齐的行指向 0 号块）、K、V 不是块长的整数倍。
不计时。
"""

import torch
import triton
import triton.language as tl

from gated_delta_rule import recurrent

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NULL_BLOCK_ID = 0  # vllm/v1/attention/backends/utils.py:56；补齐的行指向它


@triton.jit
def gdn_decode_kernel(
    q, k, v, g, beta,      # q、k：[N, H, K]；v：[N, HV, V]；g、beta：[N, HV]
    o,                     # [N, HV, V]
    state,                 # [num_slots, HV, V, K]，原地读写
    state_indices,         # [N]：每个请求的槽位号
    stride_slot,           # state.stride(0) = HV * V * K
    H: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)                 # V 方向第几段
    i_nh = tl.program_id(1)                # 请求 × value head
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)                # GQA：HV // H 个 value head 共用一个 key head

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    p_o = o + (i_n * HV + i_hv) * V + o_v

    slot = tl.load(state_indices + i_n).to(tl.int64)
    if slot <= 0:                          # 空槽位：输出写 0，不读写状态
        zero = tl.zeros([BV], dtype=tl.float32)
        tl.store(p_o, zero.to(p_o.dtype.element_ty), mask=mask_v)
        return

    p_h = state + slot * stride_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)          # [BV, BK]
    off_qk = (i_n * H + i_h) * K + o_k
    b_q = tl.load(q + off_qk, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(k + off_qk, mask=mask_k, other=0).to(tl.float32)
    off_v = (i_n * HV + i_hv) * V + o_v
    b_v = tl.load(v + off_v, mask=mask_v, other=0).to(tl.float32)
    b_g = tl.load(g + i_n * HV + i_hv).to(tl.float32)
    b_beta = tl.load(beta + i_n * HV + i_hv).to(tl.float32)

    b_h *= tl.exp(b_g)                                       # 衰减
    b_u = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))     # delta 修正：只写差额
    b_h += b_u[:, None] * b_k[None, :]                       # 外积更新
    b_o = tl.sum(b_h * b_q[None, :], 1)                      # 读出

    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
    tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)  # 写回同一个槽位


def gdn_decode(q, k, v, g, beta, state, state_indices, BV=16):
    N, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    BK = triton.next_power_of_2(K)         # 整个 K 放进一块（vLLM 也要求 NK = 1）
    o = torch.empty_like(v)
    grid = (triton.cdiv(V, BV), N * HV)
    gdn_decode_kernel[grid](
        q, k, v, g, beta, o, state, state_indices, state.stride(0),
        H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
    )
    return o


def reference(q, k, v, g, beta, state, state_indices):
    """CPU 参考：每个请求、每个 value head 调一次 recurrent 走一步。"""
    o = torch.zeros_like(v)
    state = state.clone()
    H, HV = q.shape[1], v.shape[1]
    for n in range(q.shape[0]):
        slot = int(state_indices[n])
        if slot <= NULL_BLOCK_ID:
            continue
        for hv in range(HV):
            h = hv // (HV // H)
            S = state[slot, hv].T                  # 槽位里按 [V, K] 存，recurrent 要 [K, V]
            out, S_new = recurrent(q[n, h][None], k[n, h][None], v[n, hv][None],
                                   g[n, hv][None], beta[n, hv][None], S)
            o[n, hv] = out[0]
            state[slot, hv] = S_new.T
    return o, state


def make_step(N, H, HV, K, V):
    q = torch.randn(N, H, K) * K ** -0.5
    k = torch.nn.functional.normalize(torch.randn(N, H, K), dim=-1)
    v = torch.randn(N, HV, V)
    g = torch.nn.functional.logsigmoid(torch.randn(N, HV))
    beta = torch.sigmoid(torch.randn(N, HV))
    return q, k, v, g, beta


if __name__ == "__main__":
    torch.manual_seed(0)
    N, H, HV, K, V = 4, 2, 4, 20, 24       # K、V 都不是块长（BK = 32、BV = 16）的整数倍
    num_slots = 6
    state_indices = torch.tensor([3, NULL_BLOCK_ID, 1, 5], dtype=torch.int32)  # 第 2 行是补齐行
    state0 = torch.randn(num_slots, HV, V, K)

    state_ref = state0.clone()
    state_dev = state0.clone().to(DEVICE)
    idx_dev = state_indices.to(DEVICE)
    print(f"设备 {DEVICE}；N={N}，H={H}，HV={HV}，K={K}，V={V}；"
          f"state_indices={state_indices.tolist()}")
    for step in range(2):                  # 连走两步：第二步读的是第一步写回的状态
        inputs = make_step(N, H, HV, K, V)
        o_ref, state_ref = reference(*inputs, state_ref, state_indices)
        o = gdn_decode(*(t.to(DEVICE) for t in inputs), state_dev, idx_dev)
        o, st = o.cpu(), state_dev.cpu()
        ok = torch.allclose(o, o_ref, atol=1e-5) and torch.allclose(st, state_ref, atol=1e-5)
        print(f"第 {step + 1} 步：输出最大差 {(o - o_ref).abs().max().item():.2e}，"
              f"状态最大差 {(st - state_ref).abs().max().item():.2e}，allclose {ok}")
    used = [s for s in state_indices.tolist() if s > NULL_BLOCK_ID]
    untouched = [s for s in range(num_slots) if s not in used]
    same = torch.equal(st[untouched], state0[untouched])
    print(f"空槽位和没被引用的槽位 {untouched} 原样未动：{same}")
    print(f"空槽位那一行的输出全为 0：{bool((o[1] == 0).all())}")
