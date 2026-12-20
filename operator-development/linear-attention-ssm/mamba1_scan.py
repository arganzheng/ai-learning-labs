"""Mamba-1（S6）与 Mamba-2（SSD）的分界：衰减是矩阵还是标量。

依赖：只用 torch。运行：python mamba1_scan.py

Mamba-1 一层有 D 个通道，每个通道一个 N 维状态，A 是 [D, N]（对角 SSM 的对角线）：

    h_t[d, n] = exp(dt_t[d] * A[d, n]) * h_{t-1}[d, n] + dt_t[d] * x_t[d] * B_t[n]
    y_t[d]    = sum_n C_t[n] * h_t[d, n]

每个 (d, n) 的衰减都不同，块内写不成一个 T x T 矩阵乘，只能把 h_t = a_t h_{t-1} + b_t
当成 D x N 条独立的一阶递推，用并行前缀扫描做（这里是 Hillis-Steele，log2(T) 轮，
每轮都是逐元素乘加）。

Mamba-2 把 A 退化成每个 head 一个标量，衰减 exp(dt_t * A) 与 d、n 无关，块内就是
L = (C B^T) ⊙ Gamma 一个 T x T 矩阵，输出 L @ (dt * x) 是矩阵乘。
"""

import torch

torch.manual_seed(0)
T, D, N = 8, 4, 3
f64 = torch.float64
x = torch.randn(T, D, dtype=f64)
dt = torch.nn.functional.softplus(torch.randn(T, D, dtype=f64))   # 每个通道一个步长
A = -torch.rand(D, N, dtype=f64)                                   # [D, N]
B = torch.randn(T, N, dtype=f64)
C = torch.randn(T, N, dtype=f64)

# 1. 逐 token 递推
h = torch.zeros(D, N, dtype=f64)
y_ref = []
for t in range(T):
    h = torch.exp(dt[t][:, None] * A) * h + (dt[t] * x[t])[:, None] * B[t][None, :]
    y_ref.append(h @ C[t])
y_ref = torch.stack(y_ref)

# 2. 并行前缀扫描：元素 (a_t, b_t)，组合规则 (a_j, b_j) 之后接 (a_i, b_i) = (a_i a_j, a_i b_j + b_i)
a = torch.exp(dt[:, :, None] * A)                 # [T, D, N]：每个元素自己的衰减
b = (dt * x)[:, :, None] * B[:, None, :]          # [T, D, N]
step, rounds = 1, 0
while step < T:
    a_new, b_new = a.clone(), b.clone()
    a_new[step:] = a[step:] * a[:-step]
    b_new[step:] = a[step:] * b[:-step] + b[step:]
    a, b = a_new, b_new
    step, rounds = step * 2, rounds + 1
y_scan = torch.einsum("tdn,tn->td", b, C)         # 扫完 b[t] 就是 h_t
print(f"Mamba-1：a、b 的形状 {tuple(a.shape)}，扫描 {rounds} 轮，"
      f"与递推的输出最大差 {(y_scan - y_ref).abs().max().item():.2e}")

# 3. Mamba-1 的块内「注意力矩阵」：exp 里有 n，每个通道一个 T x T
cum = torch.cumsum(dt[:, :, None] * A, 0)         # [T, D, N]
causal = torch.ones(T, T, dtype=torch.bool).tril()
diff = cum[:, None] - cum[None, :]                # [T, T, D, N]
decay = diff.masked_fill(~causal[:, :, None, None], float("-inf")).exp()
L1 = torch.einsum("in,jn,ijdn->dij", C, B, decay)                  # [D, T, T]
y1 = torch.einsum("dij,jd->id", L1, dt * x)
print(f"Mamba-1 块内：衰减张量 {tuple(decay.shape)}，L 是 {tuple(L1.shape)}（每个通道一个），"
      f"输出最大差 {(y1 - y_ref).abs().max().item():.2e}")

# 4. Mamba-2：A 是一个数，dt 每 token 一个，衰减与 d、n 无关
a2 = -0.5
dt2 = dt[:, 0]                                    # [T]
h = torch.zeros(D, N, dtype=f64)
y2_ref = []
for t in range(T):
    h = torch.exp(dt2[t] * a2) * h + dt2[t] * torch.outer(x[t], B[t])
    y2_ref.append(h @ C[t])
y2_ref = torch.stack(y2_ref)
G = torch.cumsum(dt2 * a2, 0)
Gam = (G[:, None] - G[None, :]).masked_fill(~causal, float("-inf")).exp()
L2 = (C @ B.T) * Gam                              # 一次矩阵乘 + 逐元素乘
y2 = L2 @ (dt2[:, None] * x)                      # 又一次矩阵乘：[T, T] @ [T, D]
print(f"Mamba-2 块内：L 是 {tuple(L2.shape)}（所有通道共用），"
      f"输出最大差 {(y2 - y2_ref).abs().max().item():.2e}")
