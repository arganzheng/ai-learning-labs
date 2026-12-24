"""多 adapter LoRA 线性层的最小实现：同一批里每个请求挂自己的 adapter。

依赖：只要 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU 和其他包。
运行：python lora_min.py（一两秒；随机种子固定为 0，重跑输出不变）
输出：
  1. 第二章的手算例子（hidden 4、max rank 2、5 个请求共 7 个 token，挂 adapter 0 / 1 / 无）；
  2. 四个版本（按请求循环、SGMV 按段、按 adapter 分组、gather）在手算例子上的结果与矩阵乘次数；
  3. 一个大一点的批（8 个请求、4 个 adapter、rank 不同）上四个版本和 float64 参考的误差；
  4. bf16 下 gather 版（中间结果 float32）对按请求循环的差，以及按 vLLM 测试的容忍度是否通过；
  5. vLLM 的 Triton kernel 每步要的五个元数据张量在手算例子的 7 个 token 上的值。

对应文章：《算子开发（04）：LoRA：按请求挂不同 adapter 的线性层》第二、三章。
"""

import torch

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# 计数：每个版本调了几次矩阵乘
# ---------------------------------------------------------------------------
COUNT = {"mm": 0, "bmm": 0}


def mm(a, b):
    COUNT["mm"] += 1
    return a @ b


def bmm(a, b):
    COUNT["bmm"] += 1
    return torch.bmm(a, b)


def reset_count():
    COUNT["mm"] = 0
    COUNT["bmm"] = 0


# ---------------------------------------------------------------------------
# 槽位：把各 adapter 的 A、B 堆进 [max_loras, ...] 的大张量（vLLM 的布局）
# ---------------------------------------------------------------------------
def stack_adapters(adapters, max_loras, max_rank, in_dim, out_dim, dtype=torch.float32):
    """adapters[slot] = (A, B, s)，A: [in, r]，B: [r, out]，s = alpha / r。

    返回 A_stk: [max_loras, max_rank, in]（存的是 A 的转置），
         B_stk: [max_loras, out, max_rank]（存的是 s·B 的转置）。
    rank 小于 max_rank 的 adapter 只占前 r 行 / 列，其余是 0。
    """
    A_stk = torch.zeros(max_loras, max_rank, in_dim, dtype=dtype)
    B_stk = torch.zeros(max_loras, out_dim, max_rank, dtype=dtype)
    for slot, (A, B, s) in enumerate(adapters):
        r = A.shape[1]
        A_stk[slot, :r, :] = A.T
        B_stk[slot, :, :r] = (B * s).T  # 缩放系数并进 B
    return A_stk, B_stk


# ---------------------------------------------------------------------------
# 版本一：按请求循环
# ---------------------------------------------------------------------------
def lora_naive(x, base_out, A_stk, B_stk, seq_lens, req_lora):
    """seq_lens[i] 是第 i 个请求本步的 token 数，req_lora[i] 是它的槽位（-1 = 不挂）。"""
    y = base_out.clone()
    start = 0
    for n, slot in zip(seq_lens, req_lora):
        if slot >= 0:
            rows = slice(start, start + n)
            h = mm(x[rows], A_stk[slot].T)  # shrink：[n, in] -> [n, r]
            y[rows] += mm(h, B_stk[slot].T)  # expand：[n, r] -> [n, out]，加回
        start += n
    return y


# ---------------------------------------------------------------------------
# 版本二：SGMV 的语义——连续几行同一个 adapter 算一段
# ---------------------------------------------------------------------------
def lora_sgmv(x, base_out, A_stk, B_stk, token_lora):
    y = base_out.clone()
    seg_lora, seg_len = torch.unique_consecutive(token_lora, return_counts=True)
    start = 0
    for slot, n in zip(seg_lora.tolist(), seg_len.tolist()):
        if slot >= 0:
            rows = slice(start, start + n)
            h = mm(x[rows], A_stk[slot].T)
            y[rows] += mm(h, B_stk[slot].T)
        start += n
    return y


# ---------------------------------------------------------------------------
# 版本三：按 adapter 分组再批量乘（vLLM Triton kernel 的语义）
# ---------------------------------------------------------------------------
def lora_grouped(x, base_out, A_stk, B_stk, token_lora):
    y = base_out.clone()
    _, order = torch.sort(token_lora, stable=True)  # 按槽位排好的行号
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts  # 每组在 order 里从哪开始
    for slot, st, n in zip(ids.tolist(), starts.tolist(), counts.tolist()):
        if slot < 0:
            continue
        rows = order[st : st + n]  # 这一组的原始行号，x 不搬动
        h = mm(x[rows], A_stk[slot].T)
        y.index_add_(0, rows, mm(h, B_stk[slot].T))
    return y


# ---------------------------------------------------------------------------
# 版本四：gather——每行按编号取出自己的 A、B，做批量矩阵乘（BGMV 的语义）
# ---------------------------------------------------------------------------
def lora_gather(x, base_out, A_stk, B_stk, token_lora, buf_dtype=None):
    safe = token_lora.clamp(min=0)  # -1 先当 0 取，最后再清零
    A_sel = A_stk[safe]  # [T, r, in]
    B_sel = B_stk[safe]  # [T, out, r]
    xb = x if buf_dtype is None else x.to(buf_dtype)
    h = bmm(A_sel.to(xb.dtype), xb.unsqueeze(-1))  # [T, r, 1]
    d = bmm(B_sel.to(h.dtype), h).squeeze(-1)  # [T, out]
    d = d.masked_fill((token_lora < 0).unsqueeze(-1), 0)
    return base_out + d.to(base_out.dtype)


# ---------------------------------------------------------------------------
# 参考：不经过槽位、直接用原始 A、B、s 的 float64 实现
# ---------------------------------------------------------------------------
def reference(x, W, adapters, token_lora):
    x64, W64 = x.double(), W.double()
    y = x64 @ W64
    for t, slot in enumerate(token_lora.tolist()):
        if slot >= 0:
            A, B, s = adapters[slot]
            y[t] += s * ((x64[t] @ A.double()) @ B.double())
    return y


def run_all(x, W, A_stk, B_stk, seq_lens, req_lora):
    token_lora = torch.tensor(
        [s for n, s in zip(seq_lens, req_lora) for _ in range(n)], dtype=torch.long
    )
    reset_count()
    base_out = mm(x, W)  # 基座：整批一次
    out = {}
    for name, fn, args in [
        ("按请求循环", lora_naive, (seq_lens, req_lora)),
        ("SGMV 按段", lora_sgmv, (token_lora,)),
        ("按 adapter 分组", lora_grouped, (token_lora,)),
        ("gather", lora_gather, (token_lora,)),
    ]:
        reset_count()
        y = fn(x, base_out, A_stk, B_stk, *args)
        out[name] = (y, COUNT["mm"], COUNT["bmm"])
    return token_lora, base_out, out


# ---------------------------------------------------------------------------
# 1. 手算例子
# ---------------------------------------------------------------------------
def hand_example():
    print("=== 手算例子：hidden 4、max rank 2，5 个请求共 7 个 token ===")
    W = torch.tensor(
        [[1.0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]]
    )  # [in, out]
    A0 = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])  # [4, 2]，rank 2
    B0 = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, -1]])  # [2, 4]
    s0 = 0.5  # alpha = 1，r = 2
    A1 = torch.tensor([[1.0], [0], [1], [1]])  # [4, 1]，rank 1
    B1 = torch.tensor([[0.0, 1, 0, 1]])  # [1, 4]
    s1 = 2.0  # alpha = 2，r = 1
    x = torch.tensor(
        [
            [1.0, 2, 0, 1],  # t0：R0（prefill，3 个 token），adapter 0
            [0, 2, 1, 0],  # t1：R0
            [1, 0, 1, 1],  # t2：R0
            [2, 0, 1, 1],  # t3：R1，不挂
            [0, 1, 1, 2],  # t4：R2，adapter 1
            [1, 1, 0, 0],  # t5：R3，adapter 0
            [2, 0, 1, 0],  # t6：R4，adapter 0
        ]
    )
    adapters = [(A0, B0, s0), (A1, B1, s1)]

    print("基座 xW   :", (x @ W).tolist())
    print("t0 xA0     :", (x[0] @ A0).tolist())
    print("t0 (xA0)B0 :", ((x[0] @ A0) @ B0).tolist(), " × s0 =", (s0 * (x[0] @ A0) @ B0).tolist())
    print("t4 xA1     :", (x[4] @ A1).tolist())
    print("t4 (xA1)B1 :", ((x[4] @ A1) @ B1).tolist(), " × s1 =", (s1 * (x[4] @ A1) @ B1).tolist())

    A_stk, B_stk = stack_adapters(adapters, max_loras=2, max_rank=2, in_dim=4, out_dim=4)
    print("槽位 1 的 A（转置后、补到 rank 2）:", A_stk[1].tolist())
    print("槽位 1 的 s1·B（转置后、补到 rank 2）:", B_stk[1].tolist())

    seq_lens, req_lora = [3, 1, 1, 1, 1], [0, -1, 1, 0, 0]
    token_lora, base_out, out = run_all(x, W, A_stk, B_stk, seq_lens, req_lora)
    ref = reference(x, W, adapters, token_lora)
    print("每个 token 的槽位:", token_lora.tolist())
    print("参考 y：")
    for t, row in enumerate(ref.tolist()):
        print(f"  t{t} {row}")
    print("基座矩阵乘 1 次；各版本 LoRA 部分：")
    for name, (y, n_mm, n_bmm) in out.items():
        same = torch.equal(y.double(), ref)
        print(f"  {name:<12} mm {n_mm} 次  bmm {n_bmm} 次  与参考逐位相等: {same}")
    print()


# ---------------------------------------------------------------------------
# 2. 大一点的批
# ---------------------------------------------------------------------------
def bigger_batch():
    print("=== 大一点的批：in 64、out 96，4 个 adapter（rank 8、4、8、2，max rank 8），8 个请求 ===")
    IN, OUT, MAX_LORAS, MAX_RANK = 64, 96, 4, 8
    ranks = [8, 4, 8, 2]
    W = torch.randn(IN, OUT) * 0.1
    adapters = []
    for r in ranks:
        A = torch.randn(IN, r) * 0.1
        B = torch.randn(r, OUT) * 0.1
        adapters.append((A, B, 16.0 / r))  # alpha = 16
    A_stk, B_stk = stack_adapters(adapters, MAX_LORAS, MAX_RANK, IN, OUT)

    seq_lens = [5, 1, 1, 3, 1, 1, 2, 1]  # 第 0、3 个请求在 prefill，其余在 decode
    req_lora = [0, 2, -1, 0, 0, 1, 3, 2]
    T = sum(seq_lens)
    x = torch.randn(T, IN)
    token_lora, base_out, out = run_all(x, W, A_stk, B_stk, seq_lens, req_lora)
    ref = reference(x, W, adapters, token_lora)
    print("每个 token 的槽位:", token_lora.tolist())
    seg = torch.unique_consecutive(token_lora)
    print(f"token 数 {T}，挂 LoRA 的请求 {sum(s >= 0 for s in req_lora)} 个，"
          f"挂 LoRA 的连续段 {int((seg >= 0).sum())} 段，不同 adapter {len(set(s for s in req_lora if s >= 0))} 个")
    for name, (y, n_mm, n_bmm) in out.items():
        err = (y.double() - ref).abs().max().item()
        print(f"  {name:<12} mm {n_mm:>2} 次  bmm {n_bmm} 次  与 float64 参考的最大绝对误差 {err:.2e}")
    y_ref32 = out["按请求循环"][0]
    for name in ["SGMV 按段", "按 adapter 分组", "gather"]:
        print(f"  {name} 与按请求循环逐位相等: {torch.equal(out[name][0], y_ref32)}"
              f"，最大差 {(out[name][0] - y_ref32).abs().max().item():.2e}")
    gathered = T * MAX_RANK * IN + T * OUT * MAX_RANK
    stored = len(set(s for s in req_lora if s >= 0)) * (MAX_RANK * IN + OUT * MAX_RANK)
    print(f"gather 版为每行复制出的 A、B 元素数 {gathered}，这批实际用到的 adapter 权重元素数 {stored}")
    print()
    return x, W, A_stk, B_stk, seq_lens, req_lora, token_lora


# ---------------------------------------------------------------------------
# 3. bf16：和 vLLM 测试一样，与同精度的按请求循环比，带容忍度
# ---------------------------------------------------------------------------
def bf16_check(x, W, A_stk, B_stk, seq_lens, req_lora, token_lora):
    print("=== bf16：gather 版（shrink 结果用 float32）对按请求循环（全程 bf16） ===")
    xb, Wb = x.bfloat16(), W.bfloat16()
    Ab, Bb = A_stk.bfloat16(), B_stk.bfloat16()
    base = xb @ Wb
    y_kernel = lora_gather(xb, base, Ab, Bb, token_lora, buf_dtype=torch.float32)
    y_expect = lora_naive(xb, base, Ab, Bb, seq_lens, req_lora)
    diff = (y_kernel.float() - y_expect.float()).abs().max().item()
    print(f"  逐位相等: {torch.equal(y_kernel, y_expect)}，最大绝对差 {diff:.3e}")
    for rtol, atol in [(3e-2, 2e-2), (1e-3, 1e-3)]:
        ok = torch.allclose(y_kernel.float(), y_expect.float(), rtol=rtol, atol=atol)
        print(f"  rtol={rtol:g}、atol={atol:g} 下通过: {ok}")
    print()


# ---------------------------------------------------------------------------
# 4. vLLM Triton kernel 每步要的元数据（LoRAKernelMeta.prepare_tensors 的算法）
# ---------------------------------------------------------------------------
def kernel_meta(token_lora, max_loras):
    _, order = torch.sort(token_lora, stable=True)
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    active = torch.full((max_loras + 1,), -1, dtype=torch.long)
    active[: ids.numel()] = ids
    num_tok = torch.zeros(max_loras + 1, dtype=torch.long)
    num_tok[: counts.numel()] = counts
    start = torch.zeros(max_loras + 2, dtype=torch.long)
    start[1 : 1 + counts.numel()] = torch.cumsum(counts, 0)
    return order, active, num_tok, start


def show_meta():
    print("=== vLLM 的 kernel 元数据：7 个 token，max_loras = 3 ===")
    token_lora = torch.tensor([0, 0, 0, -1, 1, 0, 0])  # t0..t6：R0 三个 token、R1、R2、R3、R4
    order, active, num_tok, start = kernel_meta(token_lora, max_loras=3)
    print("token_lora_mapping              :", token_lora.tolist())
    print("token_indices_sorted_by_lora_ids:", order.tolist())
    print("active_lora_ids                 :", active.tolist())
    print("num_tokens_per_lora             :", num_tok.tolist())
    print("lora_token_start_loc            :", start.tolist())


if __name__ == "__main__":
    hand_example()
    bf16_check(*bigger_batch())
    show_meta()
