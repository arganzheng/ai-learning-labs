"""块内解方程组的手算例子：一个 GDN head、一块 2 个 token、d_k = 2、d_v = 1。

依赖：只用 torch。运行：python gdn_solve_hand.py

    k0 = (1, 0)，k1 = (0.6, 0.8)，v = 10、20，每个 token 衰减 0.5，beta = 1

1. 初始状态全 0：逐 token 算出 u，与解方程组 (I + M) U = R 对照
2. 与状态无关的 u、w 只算一次；初始状态换成 (4, 10)，用 U = u - w S 直接得到新的 U
3. 块末状态：gamma_2 S + sum_j (gamma_2 / gamma_j) k_j u_j
"""

import torch

K = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
V = torch.tensor([[10.0], [20.0]])
alpha, beta = 0.5, 1.0


def fmt(x):
    return [round(v, 4) for v in x.flatten().tolist()]


def step_by_step(S):
    us = []
    for t in range(2):
        S = alpha * S
        old = K[t] @ S                              # 状态里在 k_t 方向上存着的旧值
        u = beta * (V[t] - old)
        S = S + torch.outer(K[t], u)
        us.append(u)
        print(f"  t{t}：旧值 {old.item():g}，u{t} = {V[t].item():g} - {old.item():g} = {u.item():g}，状态 {fmt(S)}")
    return torch.stack(us), S


gam = torch.tensor([alpha, alpha ** 2])             # 块起点状态衰减到 t0、t1
Gam = torch.tensor([[1.0, 0.0], [alpha, 1.0]])      # 第 j 个写入衰减到第 i 个 token
M = (beta * Gam * (K @ K.T)).tril(-1)
A = torch.eye(2) + M
u = torch.linalg.solve_triangular(A, beta * V, upper=False, unitriangular=True)
w = torch.linalg.solve_triangular(A, beta * gam[:, None] * K, upper=False, unitriangular=True)
print("I + M =", A.tolist())
print("u =", fmt(u), " w =", [fmt(r) for r in w])

for S0 in (torch.zeros(2, 1), torch.tensor([[4.0], [10.0]])):
    print(f"初始状态 {fmt(S0)}，逐 token：")
    U_ref, S_ref = step_by_step(S0)
    U = u - w @ S0
    S_end = gam[-1] * S0 + K.T @ (Gam[-1][:, None] * U)
    print(f"  按块：w S = {fmt(w @ S0)}，U = u - w S = {fmt(U)}，块末状态 {fmt(S_end)}")
    assert torch.allclose(U, U_ref) and torch.allclose(S_end, S_ref)
print("两种初始状态下，逐 token 与按块都一致")
