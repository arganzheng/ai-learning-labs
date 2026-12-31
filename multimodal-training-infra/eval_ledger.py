"""《评测与训练中的采样》（多模态训练 07）：训练中评测的算力账，按公式估算，不是实测。
H100 SXM BF16 稠密峰值 989 TFLOPS，MFU 0.4。"""
PEAK = 989e12
GPU_S = PEAK * 0.4       # 每卡每秒有效 FLOPs
VAE_S = PEAK * 0.2       # VAE 编码的 MFU 取 0.2
NVLINK = 300e9           # all-gather 有效带宽（单向）


def fwd(n, p_tok, layers, d, batch=1):
    """一次前向：2·P_tok·N + 4·L·N²·d（双向 attention）。"""
    return batch * (2 * p_tok * n + 4 * layers * n**2 * d)


# FLUX.1-dev，torchtitan flux_dev：256²，T5 512 token
P = 11.9e9               # 参数量：决定 all-gather 字节
PTOK = 57 * 12 * 3072**2  # 6.45B：决定 FLOPs
T5 = 4.845e12            # T5-XXL 编码 512 token
VAE = 0.27e12            # VAE 编码一张 256²
BS = 32                  # 每卡 batch，训练与验证相同

f256 = fwd(768, PTOK, 57, 3072)
f1024 = fwd(4608, PTOK, 57, 3072)

# 一步训练：DiT 全量重算 4 倍前向 + 编码
enc = BS * T5 / GPU_S + BS * VAE / VAE_S
t_step = BS * 4 * f256 / GPU_S + enc

# 生成一张图：每次前向 batch 2，FSDP 收齐参数
gather = P * 2 * 7 / 8 / NVLINK
f_cfg = fwd(768, PTOK, 57, 3072, batch=2)
t_fwd = max(f_cfg / GPU_S, gather)
t5_gather = 4.76e9 * 2 * 7 / 8 / NVLINK
t_img = 50 * t_fwd + 2 * max(T5 / GPU_S, t5_gather)
# 验证 loss 一个 batch：编码 + 一次前向
t_loss = BS * f256 / GPU_S + enc

print(f"前向 256² {f256/1e12:.2f} T，1024² {f1024/1e12:.1f} T")
print(f"一步训练 {t_step:.2f} s")
print(f"生成一次前向：计算 {f_cfg/GPU_S*1e3:.0f} ms，"
      f"all-gather {gather*1e3:.0f} ms")
print(f"生成一张图 {t_img:.2f} s，loss 一个 batch {t_loss:.2f} s")

for cnt in (50, -1, 0):
    n_img = 12 * BS if cnt == -1 else cnt
    t = n_img * t_img + 12 * t_loss
    print(f"save_img_count={cnt}: 生成 {n_img} 张，{t:.0f} s"
          f" = {t/t_step:.0f} 步，每 1000 步 +{t/(1000*t_step):.1%}")

# 另一组卡批量生成：每卡一份完整权重，不通信
img256 = (50 * 2 * f256 + 2 * T5) / GPU_S
img1024 = (50 * 2 * f1024 + 2 * T5) / GPU_S
img1024_28 = (28 * f1024 + T5) / GPU_S   # 28 步、无 CFG
print(f"每张图：256² {img256:.2f} s，1024² {img1024:.1f} s，"
      f"1024² 28 步 {img1024_28:.2f} s")

for name, n, t1 in (("FID-10K 256²", 10_000, img256),
                    ("FID-30K 256²", 30_000, img256),
                    ("FID-30K 1024²", 30_000, img1024),
                    ("GenEval 256²", 553 * 4, img256),
                    ("GenEval 1024² 28 步", 553 * 4, img1024_28)):
    gs = n * t1
    print(f"{name}: {gs/3600:.1f} GPU 时，8 卡 {gs/8/60:.0f} min"
          f" = {gs/8/t_step:.0f} 步训练")

# 异步：评测卡数 = 一次评测的 GPU 秒 / K 步的墙钟时间
for n, k in ((10_000, 1000), (10_000, 5000),
             (5_000, 5000), (30_000, 5000)):
    print(f"FID-{n//1000}K 每 {k} 步：{n*img256/(k*t_step):.1f} 张卡")

# 打分模型的算量（每张图）
inception = 2 * 5.71e9   # torchvision：5.71 G 次乘加
clip = 2 * 0.304e9 * 257 + 2 * 0.123e9 * 77
print(f"Inception {inception/1e9:.0f} GFLOPs，CLIP-L {clip/1e12:.2f} T")


# Wan2.1-14B：VBench 946 个 prompt × 5 段
def wan(n):
    return (2 * 11.95e9 * n + 4 * 40 * n**2 * 5120
            + 4 * 40 * n * 512 * 5120)


for tag, n in (("720p", 75_600), ("480p", 21 * 30 * 52)):
    gen = 100 * wan(n)
    gh = 946 * 5 * gen / GPU_S / 3600
    print(f"Wan {tag}：一段 {gen/1e15:.0f} P"
          f"（{gen/GPU_S/60:.1f} GPU 分钟）"
          f" = {gen/(3*wan(n)):.0f} 个训练样本，"
          f"VBench {gh:,.0f} GPU 时")

# Qwen3-VL-8B：每 500 步，32 个迭代 × GBS 32
ev = 32 * 32 * 84.4e12   # 一次前向：视觉 17.4 + 语言 67.0
for tag, tr in (("全量", 253e12), ("第一阶段", 158e12)):
    r = ev / (32 * tr)
    print(f"Qwen3-VL {tag}：一次验证 = {r:.1f} 步，+{r/500:.1%}")
# MMMU 900 题：每题一张 1024² 图 + 200 文本 token 的预填充
n = 1024 + 200
pre = 5.80e12 + 2 * 7.57e9 * n + 2 * 36 * n**2 * 4096
print(f"MMMU 预填充 {900*pre/1e15:.0f} P")

# EMA：diffusers 默认 decay = min((1+s)/(10+s), 0.9999)
print(f"EMA 交换搬 {2*P*4/1e9:.0f} GB，"
      f"PCIe 50 GB/s {2*P*4/50e9:.1f} s")
for s in (1_000, 9_000, 18_000, 30_000, 89_990):
    d = min((1 + s) / (10 + s), 0.9999)
    print(f"第 {s} 步：decay {d:.5f}，窗口 {1/(1-d):,.0f} 步")
