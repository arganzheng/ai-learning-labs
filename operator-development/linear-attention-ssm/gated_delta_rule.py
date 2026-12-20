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

后两段：
- 块内衰减比 exp(G_i - G_j) 要先掩码再取指数：块长 64、每 token g = -2 时，
  先取指数的写法在 fp32 下出 NaN；
- 把块起点状态 S0 从下三角方程组里拆出去（FLA 的 u、w）：u、w 各块独立，
  串行的只剩 U = u - w S。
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
    causal = torch.ones(n, n, dtype=torch.bool).tril()   # j <= i 为 True
    # Gam[i, j] = gamma_i / gamma_j；j > i 处先填 -inf，取指数后为 0
    Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
    if delta:
        # (I + M) U = R：下三角方程组，M 是块内 token 两两之间 k 的相似度
        M = (beta[:, None] * Gam * (k @ k.T)).tril(-1)
        R = beta[:, None] * (v - gam[:, None] * (k @ S0))
        U = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, R,
                                          upper=False, unitriangular=True)
    else:
        U = v
    out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam) @ U   # 块间项 + 块内项
    S_end = gam[-1] * S0 + k.T @ (torch.exp(G[-1] - G)[:, None] * U)
    return out, S_end


def chunk_forward_exp_first(q, k, v, g, beta, S0):
    """反例：先对整个 n x n 取指数再乘掩码。上三角 exp 上溢成 inf，inf * 0 = NaN。"""
    n = q.shape[0]
    G = torch.cumsum(g, 0)
    gam = torch.exp(G)
    Gam = torch.exp(G[:, None] - G[None, :])             # 上三角是 exp(正数)
    lower = torch.tril(torch.ones(n, n, dtype=q.dtype), -1)
    M = beta[:, None] * Gam * (k @ k.T) * lower          # inf * 0 = NaN
    R = beta[:, None] * (v - gam[:, None] * (k @ S0))
    U = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, R,
                                      upper=False, unitriangular=True)
    causal = torch.tril(torch.ones(n, n, dtype=q.dtype))
    out = gam[:, None] * (q @ S0) + ((q @ k.T) * Gam * causal) @ U
    S_end = gam[-1] * S0 + k.T @ (torch.exp(G[-1] - G)[:, None] * U)
    return out, S_end


def chunk_u_w(k, v, g, beta):
    """与块起点状态无关的部分：u = (I+M)^-1 beta v，w = (I+M)^-1 beta gamma k。"""
    n = k.shape[0]
    G = torch.cumsum(g, 0)
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
    A = torch.eye(n, dtype=k.dtype) + (beta[:, None] * Gam * (k @ k.T)).tril(-1)
    u = torch.linalg.solve_triangular(A, beta[:, None] * v,
                                      upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(A, (beta * torch.exp(G))[:, None] * k,
                                      upper=False, unitriangular=True)
    return u, w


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

    # 块内衰减比：块长 64、每 token g = -2（alpha = e^-2 ≈ 0.135），fp32
    print()
    n = 64
    g = torch.full((n,), -2.0)
    G = torch.cumsum(g, 0)
    diff = G[:, None] - G[None, :]
    print(f"块长 {n}：G_i - G_j 最大 {diff.max().item():.0f}")
    for dt_ in (torch.float32, torch.float16):
        limit = torch.log(torch.tensor(torch.finfo(dt_).max, dtype=torch.float32)).item()
        print(f"  {str(dt_):14s} 的 exp 在指数超过 {limit:.2f} 时上溢")
    print("先取指数：inf 个数", torch.isinf(torch.exp(diff)).sum().item(),
          " 再乘掩码后 NaN 个数",
          torch.isnan(torch.exp(diff) * torch.tril(torch.ones(n, n), -1)).sum().item())
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    safe = diff.masked_fill(~causal, float("-inf")).exp()
    print("先掩码：inf 个数", torch.isinf(safe).sum().item(),
          " NaN 个数", torch.isnan(safe).sum().item())
    q, k, v, _, beta = make_inputs(n, dk, dv, torch.float32)
    S0 = torch.zeros(dk, dv)
    o_rec, S_rec = recurrent(q, k, v, g, beta, S0)
    o_bad, S_bad = chunk_forward_exp_first(q, k, v, g, beta, S0)
    o_ok, S_ok = chunk_forward(q, k, v, g, beta, S0)
    print(f"先取指数的 chunk_forward：{n} 行输出里 "
          f"{torch.isnan(o_bad).any(1).sum().item()} 行含 NaN，"
          f"末状态含 NaN {torch.isnan(S_bad).any().item()}")
    print(f"先掩码的 chunk_forward：输出最大差 {(o_ok - o_rec).abs().max().item():.2e}"
          f"  末状态最大差 {(S_ok - S_rec).abs().max().item():.2e}")
    # 反向：torch.where 在前向里选掉了 inf，梯度里仍是 0 * inf = NaN
    m = torch.tensor([True, False])
    x1 = torch.tensor([1.0, 100.0], requires_grad=True)
    torch.where(m, x1.exp(), torch.zeros(2)).sum().backward()
    x2 = torch.tensor([1.0, 100.0], requires_grad=True)
    x2.masked_fill(~m, float("-inf")).exp().sum().backward()
    print("反向：先 exp 再 where", x1.grad.tolist(), " 先掩码再 exp", x2.grad.tolist())

    # 把 S0 拆出去：第一遍各块的 u、w 互不依赖，第二遍沿块串行，只做 U = u - w S
    print()
    T, C = 10, 4
    q, k, v, g, beta = make_inputs(T, dk, dv, torch.float64)
    S0 = torch.randn(dk, dv, dtype=torch.float64)          # 非零的初始状态（续算）
    uw = [chunk_u_w(k[s:s + C], v[s:s + C], g[s:s + C], beta[s:s + C])
          for s in range(0, T, C)]
    S = S0
    for c, s in enumerate(range(0, T, C)):
        u, w = uw[c]
        U = u - w @ S
        G = torch.cumsum(g[s:s + C], 0)
        S = torch.exp(G[-1]) * S + k[s:s + C].T @ (torch.exp(G[-1] - G)[:, None] * U)
    _, S_rec = recurrent(q, k, v, g, beta, S0)
    _, S_chk = chunked(q, k, v, g, beta, S0, C=C)
    print(f"u、w 两遍 与 递推：末状态最大差 {(S - S_rec).abs().max().item():.2e}"
          f"  与 chunked：{(S - S_chk).abs().max().item():.2e}")
