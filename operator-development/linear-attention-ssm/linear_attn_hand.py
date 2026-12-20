"""带衰减的线性注意力：3 个 token、d_k = d_v = 2 的手算例子，用三种算法各算一遍。

依赖：只用 torch。运行：python linear_attn_hand.py

    S_t = gamma * S_{t-1} + k_t v_t^T        （S 是 d_k x d_v）
    o_t = q_t^T S_t

1. 逐 token 递推（decode 的算法）
2. 一次性矩阵形式 O = (tril(Q K^T) * D) V，D[t, j] = gamma^(t - j)
3. 按块（块长 2）：块内用矩阵形式，块间传一个状态（prefill 的算法）
"""

import torch

torch.set_printoptions(precision=4, sci_mode=False)

gamma = 0.5
Q = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
K = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
V = torch.tensor([[1.0, 2.0], [3.0, 0.0], [2.0, 2.0]])
T = Q.shape[0]

# 1. 逐 token 递推
S = torch.zeros(2, 2)
out_rec = []
for t in range(T):
    S = gamma * S + torch.outer(K[t], V[t])
    out_rec.append(Q[t] @ S)
    print(f"t={t + 1}  S={S.tolist()}  o={out_rec[-1].tolist()}")
out_rec = torch.stack(out_rec)

# 2. 一次性矩阵形式
idx = torch.arange(T)
D = torch.where(idx[:, None] >= idx[None, :],
                gamma ** (idx[:, None] - idx[None, :]).float(),
                torch.zeros(()))
A = (Q @ K.T) * D
out_mat = A @ V
print("A =", A.tolist())
print("矩阵形式 O =", out_mat.tolist())

# 3. 按块：块长 C = 2
C = 2
S = torch.zeros(2, 2)
out_chunk = []
for s in range(0, T, C):
    q, k, v = Q[s:s + C], K[s:s + C], V[s:s + C]
    n = q.shape[0]
    i = torch.arange(n)
    decay_in = gamma ** (i + 1).float()               # 块起点状态衰减到第 i 个 token
    Dc = torch.where(i[:, None] >= i[None, :],
                     gamma ** (i[:, None] - i[None, :]).float(),
                     torch.zeros(()))
    inter = decay_in[:, None] * (q @ S)               # 块间项：读进入时的状态
    intra = ((q @ k.T) * Dc) @ v                      # 块内项：块内的下三角
    out_chunk.append(inter + intra)
    decay_out = gamma ** (n - 1 - i).float()          # 第 i 个 token 衰减到块末
    S = gamma ** n * S + k.T @ (decay_out[:, None] * v)
    print(f"块 {s // C + 1}: 块间项={inter.tolist()} 块内项={intra.tolist()} 结束状态={S.tolist()}")
out_chunk = torch.cat(out_chunk)

print("三种算法一致：", torch.equal(out_rec, out_mat), torch.equal(out_rec, out_chunk))
