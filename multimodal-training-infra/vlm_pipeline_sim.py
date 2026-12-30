"""《异构模型怎样切》（多模态训练 05）：Qwen3-VL-8B 四段流水线的 1F1B 模拟，按公式估算，不计段间通信。

每个前向等上一段、每个反向等下一段。改 IMGS、切分和 ETA，看第一段什么时候成为瓶颈。
用法：python vlm_pipeline_sim.py
"""
PEAK, ETA = 989e12, 0.4                       # H100 bf16 稠密峰值、MFU
TF = 1e12
# Qwen3-8B 一层、4096 个 token 的前向：线性层、因果 attention
LIN, ATT = 56.9 / 36 * TF, 4.95 / 36 * TF
HEAD = 5.1 * TF                               # lm_head 前向
VIT = 5.8 * TF                                # 一张 1024² 图的视觉编码器前向


def ms(flops):
    return flops / (PEAK * ETA) * 1e3


def durations(split, imgs, frozen=False, vit_own_stage=False):
    """每段每个 micro-batch 的前向 / 反向毫秒数。frozen=True：只训 merger。"""
    stages = (["vit"] if vit_own_stage else []) + list(range(len(split)))
    dur = {}
    for s, st in enumerate(stages):
        for i, n in enumerate(imgs):
            if st == "vit":
                f, b = n * VIT, (0 if frozen else 2 * n * VIT)
            else:
                last = st == len(split) - 1
                f = split[st] * (LIN + ATT) + (HEAD if last else 0)
                # 冻结在 merger 之后：线性层只算 dX，attention 反向约 2 倍前向
                if frozen:
                    b = split[st] * (LIN + 2 * ATT) + (HEAD if last else 0)
                else:
                    b = 2 * f
                if st == 0 and not vit_own_stage:
                    f += n * VIT
                    b += 0 if frozen else 2 * n * VIT
            dur["F", s, i], dur["B", s, i] = ms(f), ms(b)
    return len(stages), dur


def order_1f1b(p, m, s):
    """Megatron 的 1F1B：先做 p - s - 1 个前向，再一前一后，最后补完反向。"""
    w = min(p - s - 1, m)
    order = [("F", i) for i in range(w)]
    for i in range(m - w):
        order += [("F", w + i), ("B", i)]
    return order + [("B", i) for i in range(m - w, m)]


def simulate(split, imgs, **kw):
    p, dur = durations(split, imgs, **kw)
    m = len(imgs)
    orders = [order_1f1b(p, m, s) for s in range(p)]
    end, free, ptr = {}, [0.0] * p, [0] * p
    while any(ptr[s] < len(orders[s]) for s in range(p)):
        for s in range(p):
            if ptr[s] == len(orders[s]):
                continue
            k, i = orders[s][ptr[s]]
            if k == "F":                      # 前向等上一段的同一个 micro-batch
                dep = end.get(("F", s - 1, i)) if s > 0 else 0.0
            else:                             # 反向等下一段的同一个 micro-batch
                dep = end.get(("B", s + 1, i)) if s < p - 1 else end[("F", s, i)]
            if dep is None:
                continue
            end[k, s, i] = free[s] = max(free[s], dep) + dur[k, s, i]
            ptr[s] += 1
    step = max(free)
    busy = sum(dur.values())
    return step, 1 - busy / (p * step)


IMGS = [3, 0, 2, 1, 0, 3, 1, 2]               # 8 个 micro-batch，共 12 张图
CASES = [
    ("纯文本，10/10/10/6", (10, 10, 10, 6), [0] * 8, {}),
    ("图像数 3,0,2,1,0,3,1,2，切法不变", (10, 10, 10, 6), IMGS, {}),
    ("同样 12 张图、每个 1 或 2 张，切法不变", (10, 10, 10, 6), [1, 2] * 4, {}),
    ("图像数 3,0,2,1,0,3,1,2，重切 6/11/11/8", (6, 11, 11, 8), IMGS, {}),
    ("视觉编码器单独一段（5 张卡）", (10, 10, 10, 6), IMGS, {"vit_own_stage": True}),
]
for frozen in (False, True):
    print("只训 merger" if frozen else "全量训练")
    for name, split, imgs, kw in CASES:
        for rep in (1, 4):                    # m = 8 与 m = 32
            step, bubble = simulate(split, imgs * rep, frozen=frozen, **kw)
            print(f"  {name}  m={8 * rep}  步时间 {step:.0f} ms  气泡 {bubble:.1%}")
