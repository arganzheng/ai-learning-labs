"""最小的 GDN prefill Triton 版：一个请求，块内并行，状态沿块串行传，末状态写回槽位。

三个 kernel，对应 gated_delta_rule.py 里「先算 u、w，再沿块串行」的做法：
1. gdn_uw_kernel      每个 program 一块 × 一个 value head：块内累计衰减 G，解方程组得 u、w（各块同时算）
2. gdn_chain_kernel   每个 program 一段 BV 行 × 一个 value head：for 循环走完所有块，U = u - w S，
                      更新状态，记下每块开始时的状态 h（块与块之间串行）
3. gdn_out_kernel     每个 program 一段 BV 行 × 一块 × 一个 value head：块间项 + 块内项（各块同时算）

对拍：逐 token 递推 recurrent；再用 triton_gdn_decode.py 的单步 kernel 从同一个槽位接着走。

运行：python triton_gdn_prefill.py；没有显卡时 TRITON_INTERPRET=1 python triton_gdn_prefill.py
"""

import torch
import triton
import triton.language as tl

from gated_delta_rule import recurrent
from triton_gdn_decode import gdn_decode

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def gdn_uw_kernel(
    k, v, g, beta,         # k：[T, H, K]；v：[T, HV, V]；g、beta：[T, HV]
    G, u, w,               # 输出：[T, HV]、[T, HV, V]、[T, HV, K]
    T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    C: tl.constexpr, BK: tl.constexpr, BVF: tl.constexpr,
):
    i_c = tl.program_id(0)                 # 第几块
    i_hv = tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_c = tl.arange(0, C)                  # 块内序号
    o_t = i_c * C + o_c                    # 绝对位置
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BVF)
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k < K)[None, :]
    m_tv = m_t[:, None] & (o_v < V)[None, :]

    b_k = tl.load(k + (o_t[:, None] * H + i_h) * K + o_k[None, :], mask=m_tk, other=0).to(tl.float32)
    b_v = tl.load(v + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], mask=m_tv, other=0).to(tl.float32)
    b_g = tl.load(g + o_t * HV + i_hv, mask=m_t, other=0).to(tl.float32)
    b_beta = tl.load(beta + o_t * HV + i_hv, mask=m_t, other=0).to(tl.float32)

    b_G = tl.cumsum(b_g, 0)                                       # 块内累计 log 衰减
    strict = o_c[:, None] > o_c[None, :]                          # 严格下三角
    b_Gam = tl.where(strict, tl.exp(b_G[:, None] - b_G[None, :]), 0.0)
    b_M = b_beta[:, None] * b_Gam * tl.dot(b_k, tl.trans(b_k))    # [C, C]

    b_u = b_beta[:, None] * b_v                                   # 两个右端项，都与状态无关
    b_w = (b_beta * tl.exp(b_G))[:, None] * b_k
    for j in range(C):                                            # 前代：第 j 行已定，从后面各行减掉它的贡献
        m_j = tl.sum(tl.where(o_c[None, :] == j, b_M, 0.0), 1)    # M 的第 j 列
        u_j = tl.sum(tl.where(o_c[:, None] == j, b_u, 0.0), 0)
        w_j = tl.sum(tl.where(o_c[:, None] == j, b_w, 0.0), 0)
        b_u -= m_j[:, None] * u_j[None, :]
        b_w -= m_j[:, None] * w_j[None, :]

    tl.store(G + o_t * HV + i_hv, b_G, mask=m_t)
    tl.store(u + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_u, mask=m_tv)
    tl.store(w + (o_t[:, None] * HV + i_hv) * K + o_k[None, :], b_w, mask=m_tk)


@triton.jit
def gdn_chain_kernel(
    k, G, u, w,
    U, h,                  # 输出：[T, HV, V]；[NC, HV, V, K]，每块开始时的状态
    state, slot, stride_slot,
    T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)                 # V 方向第几段
    i_hv = tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_c = tl.arange(0, C)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_vk = (o_v < V)[:, None] & (o_k < K)[None, :]
    off_vk = i_hv * V * K + o_v[:, None] * K + o_k[None, :]

    p_state = state + slot * stride_slot + off_vk
    b_h = tl.load(p_state, mask=m_vk, other=0).to(tl.float32)     # [BV, BK]
    for i_c in range(tl.cdiv(T, C)):                              # 唯一串行的循环：每块一步
        tl.store(h + i_c * HV * V * K + off_vk, b_h, mask=m_vk)   # 记下这一块开始时的状态
        o_t = i_c * C + o_c
        m_t = o_t < T
        m_tk = m_t[:, None] & (o_k < K)[None, :]
        m_tv = m_t[:, None] & (o_v < V)[None, :]
        b_w = tl.load(w + (o_t[:, None] * HV + i_hv) * K + o_k[None, :], mask=m_tk, other=0)
        b_u = tl.load(u + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], mask=m_tv, other=0)
        b_U = b_u - tl.dot(b_w, tl.trans(b_h))                    # U = u - w S
        tl.store(U + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_U, mask=m_tv)

        last = tl.minimum((i_c + 1) * C, T) - 1                   # 这一块的最后一个 token
        g_last = tl.load(G + last * HV + i_hv)
        b_G = tl.load(G + o_t * HV + i_hv, mask=m_t, other=0)
        b_dec = tl.where(m_t, tl.exp(g_last - b_G), 0.0)          # 每个 token 的写入衰减到块末
        b_k = tl.load(k + (o_t[:, None] * H + i_h) * K + o_k[None, :], mask=m_tk, other=0).to(tl.float32)
        b_h = tl.exp(g_last) * b_h + tl.dot(tl.trans(b_U * b_dec[:, None]), b_k)
    tl.store(p_state, b_h.to(p_state.dtype.element_ty), mask=m_vk)  # 末状态写回槽位


@triton.jit
def gdn_out_kernel(
    q, k, G, U, h,
    o,                     # 输出：[T, HV, V]
    T,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    C: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_chv = tl.program_id(1)               # 块 × value head
    i_c = i_chv // HV
    i_hv = i_chv % HV
    i_h = i_hv // (HV // H)
    o_c = tl.arange(0, C)
    o_t = i_c * C + o_c
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    m_tk = m_t[:, None] & (o_k < K)[None, :]
    m_tv = m_t[:, None] & (o_v < V)[None, :]
    m_vk = (o_v < V)[:, None] & (o_k < K)[None, :]

    off_qk = (o_t[:, None] * H + i_h) * K + o_k[None, :]
    b_q = tl.load(q + off_qk, mask=m_tk, other=0).to(tl.float32)
    b_k = tl.load(k + off_qk, mask=m_tk, other=0).to(tl.float32)
    b_G = tl.load(G + o_t * HV + i_hv, mask=m_t, other=0)
    b_U = tl.load(U + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], mask=m_tv, other=0)
    b_h = tl.load(h + i_c * HV * V * K + i_hv * V * K + o_v[:, None] * K + o_k[None, :],
                  mask=m_vk, other=0)                              # 自己这一块开始时的状态

    b_o = tl.exp(b_G)[:, None] * tl.dot(b_q, tl.trans(b_h))       # 块间项
    causal = o_c[:, None] >= o_c[None, :]
    b_A = tl.where(causal, tl.dot(b_q, tl.trans(b_k)) * tl.exp(b_G[:, None] - b_G[None, :]), 0.0)
    b_o += tl.dot(b_A, b_U)                                       # 块内项
    tl.store(o + (o_t[:, None] * HV + i_hv) * V + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)


def gdn_prefill(q, k, v, g, beta, state, slot, C=16, BV=16):
    """一个请求的 T 个 token：读 state[slot] 当初始状态，算完把末状态写回 state[slot]。"""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    NC, NV = triton.cdiv(T, C), triton.cdiv(V, BV)
    BK, BVF = triton.next_power_of_2(K), triton.next_power_of_2(V)
    f32 = dict(dtype=torch.float32, device=q.device)
    G = torch.empty(T, HV, **f32)
    u, U = torch.empty(T, HV, V, **f32), torch.empty(T, HV, V, **f32)
    w = torch.empty(T, HV, K, **f32)
    h = torch.empty(NC, HV, V, K, **f32)
    o = torch.empty_like(v)
    dims = dict(H=H, HV=HV, K=K, V=V, C=C, BK=BK)
    gdn_uw_kernel[(NC, HV)](k, v, g, beta, G, u, w, T, BVF=BVF, **dims)
    gdn_chain_kernel[(NV, HV)](k, G, u, w, U, h, state, slot, state.stride(0), T, BV=BV, **dims)
    gdn_out_kernel[(NV, NC * HV)](q, k, G, U, h, o, T, BV=BV, **dims)
    return o, h


def make_tokens(T, H, HV, K, V):
    q = torch.randn(T, H, K) * K ** -0.5
    k = torch.nn.functional.normalize(torch.randn(T, H, K), dim=-1)
    v = torch.randn(T, HV, V)
    g = torch.nn.functional.logsigmoid(torch.randn(T, HV))
    beta = torch.sigmoid(torch.randn(T, HV))
    return q, k, v, g, beta


def reference(q, k, v, g, beta, S0):
    """CPU 参考：每个 value head 调一次 recurrent，逐 token 走完；S0、返回的状态按 [HV, V, K] 存。"""
    H, HV = q.shape[1], v.shape[1]
    outs, states = [], []
    for hv in range(HV):
        h = hv // (HV // H)
        out, S = recurrent(q[:, h], k[:, h], v[:, hv], g[:, hv], beta[:, hv], S0[hv].T)
        outs.append(out)
        states.append(S.T)
    return torch.stack(outs, 1), torch.stack(states)


def diff(a, b):
    return (a.cpu() - b).abs().max().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    T, H, HV, K, V, C = 42, 2, 4, 20, 24, 16      # 前 40 个 token prefill，后 2 个 decode
    P, slot, num_slots = 40, 2, 4
    x = make_tokens(T, H, HV, K, V)
    state0 = torch.randn(num_slots, HV, V, K)     # 槽位里已有非零状态：相当于续算
    o_ref, _ = reference(*x, state0[slot])
    _, S_ref = reference(*(t[:P] for t in x), state0[slot])
    dev = [t.to(DEVICE) for t in x]

    state = state0.clone().to(DEVICE)
    o, h = gdn_prefill(*(t[:P] for t in dev), state, slot, C=C)
    print(f"设备 {DEVICE}；{P} 个 token，块长 {C}，切成 {h.shape[0]} 块；h 的形状 {tuple(h.shape)}")
    print(f"一次 prefill 对逐 token 递推：输出最大差 {diff(o, o_ref[:P]):.2e}，末状态最大差 {diff(state[slot], S_ref):.2e}")
    for c in range(h.shape[0]):
        _, S_c = reference(*(t[:c * C] for t in x), state0[slot]) if c else (None, state0[slot])
        print(f"  h[{c}] 对递推走完 {c * C:2d} 个 token 的状态：最大差 {diff(h[c], S_c):.2e}")
    others = [s for s in range(num_slots) if s != slot]
    print(f"别的槽位 {others} 原样未动：{torch.equal(state[others].cpu(), state0[others])}")

    idx = torch.tensor([slot], dtype=torch.int32, device=DEVICE)
    o_dec = torch.cat([gdn_decode(*(t[p:p + 1] for t in dev), state, idx) for p in range(P, T)])
    print(f"接着 decode {T - P} 步（同一个槽位）：输出最大差 {diff(o_dec, o_ref[P:]):.2e}")

    state2 = state0.clone().to(DEVICE)
    o1, _ = gdn_prefill(*(t[:23] for t in dev), state2, slot, C=C)
    o2, _ = gdn_prefill(*(t[23:P] for t in dev), state2, slot, C=C)
    print(f"分 23 + 17 两段 prefill：输出最大差 {diff(torch.cat([o1, o2]), o_ref[:P]):.2e}，"
          f"末状态最大差 {diff(state2[slot], S_ref):.2e}")
