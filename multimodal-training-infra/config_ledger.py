"""《多模态与生成模型训练（10）：配置推导与排障》两个案例的每卡显存与步时间。
按公式估算（H100 BF16 989 TFLOPS，MFU 0.4），不是实测。只用标准库。"""
import random

GIB = 2 ** 30
BUDGET = 72.0                                  # 每卡预算，GiB


def activation(tokens, d, f, layers, tp=1, sp=False):
    """每层每 token：18d + 4f 字节；其中 10d 在 LayerNorm、残差处，不开 SP 时每张 TP 卡各存一份。"""
    whole, split = 10 * d, 8 * d + 4 * f
    return tokens * layers * ((whole / tp if sp else whole) + split / tp) / GIB


def qwen3_vl(tp, dp, images, texts, sp=False):
    """Qwen3-VL-8B 全量 SFT。images / texts 是最重的 micro-batch 里两类样本的个数。"""
    state = 8.767e9 / tp * (2 + 4 + 12 / dp) / GIB
    tokens = 4096 * images + 512 * texts
    llm = activation(tokens, 4096, 12288, 36, tp, sp)
    logits = tokens * 151936 * 6 / tp / GIB    # bf16 一份、fp32 一份
    vit = activation(3 * 4096 * images, 1152, 4304, 27, tp)     # 每张图 4096 个 patch，视觉编码器不开 SP
    return state, llm + logits, vit


def expected_step(n=200_000, seed=1):
    """每个 rank 8 个样本、各有一半概率是图文：4 个 rank 里最忙的那个。"""
    rng = random.Random(seed)
    worst = [max(bin(rng.getrandbits(8)).count("1") for _ in range(4)) for _ in range(n)]
    k = sum(worst) / n
    return k, k * 0.320 + (8 - k) * 0.030


def wan(recomputed, layers=40):
    """Wan2.1-14B，TP 2 × CP 4 × DP 4，75,600 个 token。"""
    state = 14.3e9 / 2 * (2 + 2 + 12 / 16) / GIB
    keep = 75600 * (18 * 5120 + 4 * 13824) / 8 / GIB
    inp = 75600 * 2 * 5120 / 8 / GIB
    act = (layers - recomputed) * keep + recomputed * inp + (keep if recomputed else 0)
    seconds = 6.52e15 * (3 + recomputed / layers) / 8 / (989e12 * 0.4)
    return state, act, seconds


if __name__ == "__main__":
    print("案例一：Qwen3-VL-8B，8 张 H100，每卡 GiB")
    for name, args in [("TP1 DP8 mbs1", (1, 8, 1, 0)), ("TP2 DP4 mbs2", (2, 4, 2, 0)),
                       ("TP2 DP4 mbs2 SP", (2, 4, 2, 0, True)), ("TP2 DP4 mbs1", (2, 4, 1, 0)),
                       ("TP4 DP2 mbs2", (4, 2, 2, 0)), ("TP2 DP4 配对", (2, 4, 1, 1)),
                       ("TP2 DP4 两个文本", (2, 4, 0, 2))]:
        s, l, v = qwen3_vl(*args)
        print(f"  {name:18s} 训练状态 {s:5.1f}  语言模型 {l:5.1f}  视觉 {v:5.1f}  合计 {s + l + v:5.1f}"
              f"  {'放得下' if s + l + v <= BUDGET else '放不下'}")
    k, t = expected_step()
    print(f"  随机分配：最忙的 rank 平均 {k:.2f} 个图文样本，一步 {t:.2f} s；均衡 1.40 s，多 {t / 1.40 - 1:.0%}")
    print("案例二：Wan2.1-14B，32 张 H100")
    for r in (40, 15, 13, 11, 10, 0):
        s, a, sec = wan(r)
        print(f"  重算 {r:2d} 层  训练状态 {s:.1f}  激活 {a:5.1f}  合计 {s + a:5.1f} GiB  一个 micro-batch {sec:.2f} s"
              f"  {'放得下' if s + a <= BUDGET else '放不下'}")
