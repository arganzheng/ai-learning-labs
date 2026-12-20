"""FP8 KV cache 的写入量化与读取：几个数的手算对照，以及两种读法（先反量化再算、scale 并进分数）。

依赖：PyTorch 2.1 及以上（要有 torch.float8_e4m3fn；CPU 即可，在 PyTorch 2.2.2 上跑过）。
运行：python fp8_kv_cache.py（一两秒；随机种子固定为 0，重跑输出不变）
输出：
  1. 四个 K 值按 k_scale = 0.02 存成 E4M3 再读回，和一个 q 的点积用两种读法各算一次；
  2. 一个请求、64 个历史 token 的 decode attention：bf16 参考、FP8 KV 先反量化、
     FP8 KV 加 FP8 Q 并把 scale 并进分数，三者的最大误差；scale 用校准值和默认的 1.0 各跑一次。

CPU 上没有 FP8 矩阵乘：FP8 的数先无损转回 float32 再乘，数值上等于 FP8 Tensor Core 乘、FP32 累加。

对应文章：《算子开发（05）：attention 后端与 KV cache》第四章「FP8 与 NVFP4 KV cache：scale 从哪来，读取时谁来反量化」。
"""

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def to_fp8(x, scale):
    """写入侧：除以 scale、截到 ±448、舍入到最近的 E4M3 数。返回 FP8 张量（每个数 1 字节）。"""
    return (x / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)


def hand_example():
    k = torch.tensor([0.53, -1.20, 0.074, 3.1])
    q = torch.tensor([1.0, 0.5, -2.0, 0.25])
    k_scale = 0.02
    k_fp8 = to_fp8(k, k_scale)
    stored = k_fp8.float()
    print("k / k_scale        :", [round(v, 3) for v in (k / k_scale).tolist()])
    print("存下的 E4M3 数      :", stored.tolist())
    print("读回 = 存的数 × 0.02:", [round(v, 4) for v in (stored * k_scale).tolist()])
    # 读法一：先反量化成浮点，再和 q 点积
    dot_dequant = (q * (stored * k_scale)).sum().item()
    # 读法二：q 和存下的数直接点积，最后乘一次 k_scale（kernel 把它并进 softmax 的缩放）
    raw = (q * stored).sum().item()
    print(f"读法一 先反量化再点积: {dot_dequant:.4f}")
    print(f"读法二 点积 {raw} 再 × 0.02: {raw * k_scale:.4f}")
    print(f"原始 k 的点积       : {(q * k).sum().item():.4f}")


def decode_attention(q, k, v, sm_scale):
    """一个 decode token、H 个 head：q [H, D]，k、v [L, H, D]。"""
    s = torch.einsum("hd,lhd->hl", q, k) * sm_scale
    p = torch.softmax(s, dim=-1)
    return torch.einsum("hl,lhd->hd", p, v)


def fp8_paths(q, k, v, k_scale, v_scale, q_scale, sm_scale):
    k8, v8 = to_fp8(k, k_scale), to_fp8(v, v_scale)
    # 读法一（Triton 在 Q 不是 FP8 时、TRITON_MLA）：读一块就反量化成 Q 的精度再算
    out_dequant = decode_attention(q, k8.float() * k_scale, v8.float() * v_scale, sm_scale)
    # 读法二（FLASH_ATTN、FLASHINFER 的 FP8 Q 路径）：Q 也量化，矩阵乘用 FP8 原值，
    # 分数乘 sm_scale × q_scale × k_scale，输出乘 v_scale
    q8 = to_fp8(q, q_scale)
    s = torch.einsum("hd,lhd->hl", q8.float(), k8.float()) * (sm_scale * q_scale * k_scale)
    p = torch.softmax(s, dim=-1)
    out_fold = torch.einsum("hl,lhd->hd", p, v8.float()) * v_scale
    return out_dequant, out_fold


def attention_example():
    torch.manual_seed(0)
    L, H, D = 64, 2, 8
    sm_scale = D ** -0.5
    q = torch.randn(H, D)
    k = torch.randn(L, H, D) * 0.002       # 数值都很小：不校准、scale 取 1.0 时大多落进 E4M3 的次正规数
    v = torch.randn(L, H, D) * 0.002
    ref = decode_attention(q, k, v, sm_scale)
    calibrated = (k.abs().max() / FP8_MAX, v.abs().max() / FP8_MAX, q.abs().max() / FP8_MAX)
    for name, (ks, vs, qs) in [("校准过的 scale", calibrated), ("默认 scale 1.0", (1.0, 1.0, 1.0))]:
        ks, vs, qs = float(ks), float(vs), float(qs)
        out_dq, out_fold = fp8_paths(q, k, v, ks, vs, qs, sm_scale)
        rel = lambda o: ((o - ref).abs().mean() / ref.abs().mean()).item()
        print(f"{name}: k_scale={ks:.3g} v_scale={vs:.3g}  "
              f"先反量化 相对误差={rel(out_dq):.4f}  FP8 Q 并 scale 相对误差={rel(out_fold):.4f}")


if __name__ == "__main__":
    print("== 手算例子 ==")
    hand_example()
    print("== 一个 decode token 对 64 个历史 token ==")
    attention_example()
