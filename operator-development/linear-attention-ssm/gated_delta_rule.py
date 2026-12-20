"""Gated DeltaNet 的最小实现：逐 token 递推、按块并行、decode 一步，三者对照。

依赖：只用 torch。运行：python gated_delta_rule.py

一个 head 的递推（和 vLLM v0.35.0 的 fused_recurrent_gated_delta_rule_fwd_kernel
同一个算式，那里状态按 [V, K] 存，这里按 [K, V] 存，互为转置）：

    alpha_t = exp(g_t)                     # 遗忘门，0 到 1
    u_t     = beta_t * (v_t - alpha_t * S_{t-1}^T k_t)
    S_t     = alpha_t * S_{t-1} + k_t u_t^T
    o_t     = S_t^T (scale * q_t)

再用同一套代码跑 Mamba2：beta = 1、不做 delta 修正时它就是带逐 token 衰减的
线性注意力，C、B、dt * x 分别当 q、k、v。
"""

import torch

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)


def recurrent(q, k, v, g, beta, S0, delta=True):
    """逐 token 递推。q、k: [T, dk]，v: [T, dv]，g、beta: [T]，S0: [dk, dv]。"""
    S = S0.clone()
    out = []
    for t in range(q.shape[0]):
        alpha = torch.exp(g[t])
        S = alpha * S                                   # 先遗忘
        if delta:
            u = beta[t] * (v[t] - S.T @ k[t])           # 只写「新值 - 旧值」
        else:
            u = v[t]                                    # 线性注意力 / Mamba2：直接写
        S = S + torch.outer(k[t], u)
        out.append(S.T @ q[t])
    return torch.stack(out), S


def chunk_forward(q, k, v, g, beta, S0, delta=True):
    """一块：块内全是矩阵运算，只读块起点的状态 S0，返回输出和块末的状态。"""
    n = q.shape[0]
    G = torch.cumsum(g, 0)                               # log 累计衰减，gamma_i = exp(G_i)
    gam = torch.exp(G)
    Gam = torch.exp(G[:, None] - G[None, :])             # gamma_i / gamma_j
    lower = torch.tril(torch.ones(n, n, dtype=q.dtype), -1)
    if delta:
        # (I + M) U = R：下三角方程组，M 是块内 token 两两之间 k 的相似度
        M = beta[:, None] * Gam * (k @ k.T) * lower
        R = beta[:, None] * (v - gam[:, None] * (k @ S0))
        U = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, R,
                                          upper=False, unitriangular=True)
    else:
        U = v
    causal = torch.tril(torch.ones(n, n, dtype=q.dtype))
    out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam * causal) @ U   # 块间项 + 块内项
    S_end = gam[-1] * S0 + k.T @ (torch.exp(G[-1] - G)[:, None] * U)
    return out, S_end


def chunked(q, k, v, g, beta, S0, C=4, delta=True):
    """按块扫描：块与块之间只传一个 [dk, dv] 的状态。"""
    S = S0
    outs = []
    for s in range(0, q.shape[0], C):
        o, S = chunk_forward(q[s:s + C], k[s:s + C], v[s:s + C],
                             g[s:s + C], beta[s:s + C], S, delta)
        outs.append(o)
    return torch.cat(outs), S


def decode_step(state_pool, slot, q, k, v, g, beta, delta=True):
    """decode 一步：从槽位读状态，更新一次，原地写回。"""
    S = state_pool[slot]
    o, S_new = recurrent(q[None], k[None], v[None], g[None], beta[None], S, delta)
    state_pool[slot] = S_new                             # 覆盖写：旧状态没了
    return o[0]


def make_inputs(T, dk, dv, dtype):
    q = torch.randn(T, dk, dtype=dtype) * dk ** -0.5
    k = torch.nn.functional.normalize(torch.randn(T, dk, dtype=dtype), dim=-1)
    v = torch.randn(T, dv, dtype=dtype)
    g = torch.nn.functional.logsigmoid(torch.randn(T, dtype=dtype))   # g < 0
    beta = torch.sigmoid(torch.randn(T, dtype=dtype))
    return q, k, v, g, beta


if __name__ == "__main__":
    T, dk, dv = 10, 8, 8
    for dtype in (torch.float64, torch.float32):
        q, k, v, g, beta = make_inputs(T, dk, dv, dtype)
        S0 = torch.zeros(dk, dv, dtype=dtype)
        o_rec, S_rec = recurrent(q, k, v, g, beta, S0)
        for C in (1, 4, 16):
            o_chk, S_chk = chunked(q, k, v, g, beta, S0, C=C)
            print(f"{str(dtype):14s} 块长 {C:2d}: 输出最大差 {(o_rec - o_chk).abs().max().item():.2e}"
                  f"  末状态最大差 {(S_rec - S_chk).abs().max().item():.2e}")

    # prefill 7 个 token（按块），再 decode 3 步（逐 token），和一口气递推 10 步比
    q, k, v, g, beta = make_inputs(T, dk, dv, torch.float32)
    pool = torch.zeros(4, dk, dv)                        # 4 个槽位，0 号留作空槽
    slot = 2
    o_pre, pool[slot] = chunked(q[:7], k[:7], v[:7], g[:7], beta[:7], pool[slot], C=4)
    o_dec = torch.stack([decode_step(pool, slot, q[t], k[t], v[t], g[t], beta[t])
                         for t in range(7, 10)])
    o_ref, S_ref = recurrent(q, k, v, g, beta, torch.zeros(dk, dv))
    print("prefill 7 + decode 3 与递推 10 步：输出最大差",
          f"{(torch.cat([o_pre, o_dec]) - o_ref).abs().max().item():.2e}",
          " 槽位里的状态最大差", f"{(pool[slot] - S_ref).abs().max().item():.2e}")

    # Mamba2 当成不带 delta 修正的线性注意力：C -> q，B -> k，dt * x -> v，A * dt -> g
    P, N = 4, 8                                           # head_dim、d_state
    x = torch.randn(T, P, dtype=torch.float64)
    B = torch.randn(T, N, dtype=torch.float64)
    Cm = torch.randn(T, N, dtype=torch.float64)
    dt = torch.nn.functional.softplus(torch.randn(T, dtype=torch.float64))
    A = -torch.rand((), dtype=torch.float64)              # 每个 head 一个负数
    h = torch.zeros(P, N, dtype=torch.float64)            # Mamba2 的状态按 [P, N] 存
    y_ref = []
    for t in range(T):
        h = torch.exp(A * dt[t]) * h + dt[t] * torch.outer(x[t], B[t])
        y_ref.append(h @ Cm[t])
    y_ref = torch.stack(y_ref)
    y_chk, _ = chunked(Cm, B, dt[:, None] * x, A * dt, torch.ones(T, dtype=torch.float64),
                       torch.zeros(N, P, dtype=torch.float64), C=4, delta=False)
    print(f"Mamba2 递推 与 按块线性注意力：输出最大差 {(y_ref - y_chk).abs().max().item():.2e}")
