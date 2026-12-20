"""同一个线性层（Llama 3 8B 的 qkv_proj）在三种格式、两个 batch 下的 FLOPs、字节数与时间下界。

依赖：只用 Python 标准库，不需要 PyTorch 和 GPU。
运行：python format_roofline.py（瞬间完成；输出是确定的）
输出：每种（格式，M）一行：FLOPs、字节数、算术强度、按访存算的时间、按算力算的时间、哪一项更大；
最后是每种格式从受访存限制变成受算力限制的 M。

硬件数字是 H100 SXM 的公开标称值（BF16 dense 989 TFLOPS、FP8 dense 1979 TFLOPS、
HBM3 3.35 TB/s），与《前向的算量与访存量》一文相同。时间下界 = max(FLOPs / 峰值算力, 字节 / 带宽)，
是理论下界，不是实测。

对应文章：《算子开发（03）：低比特线性层》第五章「格式怎么选」。
"""

K, N = 4096, 6144          # qkv_proj：输入维、输出维
GROUP = 128                # W4A16 的 group_size
BW = 3.35e12               # HBM 带宽，字节 / 秒
PEAK = {"bf16": 989e12, "fp8": 1979e12}   # Tensor Core 峰值，FLOP / 秒

# 格式 -> (权重字节, 每个激活元素的字节, 矩阵乘用哪种 Tensor Core)
FORMATS = {
    "BF16":      (K * N * 2, 2, "bf16"),
    "W4A16":     (K * N // 2 + (K // GROUP) * N * 2, 2, "bf16"),  # 4 bit 权重 + bf16 scale
    "W8A8 FP8":  (K * N * 1, 1, "fp8"),                            # 按张量的 scale 忽略不计
}


def cost(fmt, M):
    w_bytes, a_elem, core = FORMATS[fmt]
    flops = 2 * M * K * N
    bytes_ = w_bytes + M * K * a_elem + M * N * 2      # 权重 + 输入激活 + bf16 输出
    t_mem = bytes_ / BW
    t_math = flops / PEAK[core]
    return flops, bytes_, t_mem, t_math


print(f"{'格式':<10}{'M':>6}{'GFLOP':>9}{'MB':>9}{'FLOP/B':>9}{'访存 µs':>10}{'算力 µs':>10}  受谁限制")
for M in (8, 4096):
    for fmt in FORMATS:
        flops, b, tm, tc = cost(fmt, M)
        bound = "访存" if tm > tc else "算力"
        print(f"{fmt:<10}{M:>6}{flops / 1e9:>9.3f}{b / 1e6:>9.2f}{flops / b:>9.1f}"
              f"{tm * 1e6:>10.2f}{tc * 1e6:>10.2f}  {bound}")

print("\n访存时间 = 算力时间 的 M（交叉点）：")
for fmt in FORMATS:
    M = 1
    while True:
        _, _, tm, tc = cost(fmt, M)
        if tc >= tm:
            break
        M += 1
    print(f"{fmt:<10} M = {M}")
