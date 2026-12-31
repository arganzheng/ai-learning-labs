"""投机解码验证的四步各写出什么：把 vLLM v0.35.0 的四个 Triton kernel 换成 Python 循环，打印中间数组。

对应文章《算子开发：采样算子——每步按请求选实现》第八章第 3 节。例子是 R1：草稿 [3, 2]，占 3 行 logits；
词表 6 个词，每块 3 个词（真实的 kernel 是 8192 个和 1024 个）。温度已经除过，没有 top-k / top-p。

依赖：只要标准库。
运行：python spec_decode_four_kernels.py（无参数，没有随机数：验证用的 u 和重抽用的噪声都写死）
"""
import math

INF, BLOCK, V = float("inf"), 3, 6
P = [[.08, .28, .04, .40, .15, .05], [.10, .40, .10, .10, .20, .10], [.50, .10, .10, .10, .10, .10]]
Q = [[.08, .18, .04, .60, .05, .05], [.10, .10, .50, .10, .10, .10]]
SCALE = [25, 10, 10]                                   # logits 加减同一个数，概率不变
target = [[math.log(p * c) for p in row] for row, c in zip(P, SCALE)]
draft = [[math.log(q * 10) for q in row] for row in Q]
draft_token = [3, 2]
u = [0.5, 0.7]
u_resample = [None, 0.30, None, None, 0.60, None]      # 只有多出来的两个词用得上


def r(v, n=2):
    return "-inf" if v == -INF else round(v, n)


def local_stats(row):
    """kernel 1：一块一个 program，写（这块的最大值，exp(z - 最大值) 之和）。"""
    out = []
    for b in range(0, V, BLOCK):
        z = row[b:b + BLOCK]
        m = max(z)
        out.append((m, sum(math.exp(v - m) for v in z)))
    return out


def global_lse(stats):
    """由各块的两个数合成整行的 logsumexp。"""
    m = max(a for a, _ in stats)
    return m + math.log(sum(s * math.exp(a - m) for a, s in stats))


def main():
    print("== kernel 1：每块的最大值与指数和 ==")
    n = len(draft_token)
    t_stats, d_stats = [local_stats(target[i]) for i in range(n)], [local_stats(draft[i]) for i in range(n)]
    for i in range(n):
        print(f"行 {i + 1} 目标", [(r(a), r(s, 3)) for a, s in t_stats[i]], "→ lse", r(global_lse(t_stats[i])),
              " 草稿", [(r(a), r(s, 3)) for a, s in d_stats[i]], "→ lse", r(global_lse(d_stats[i])))
    print("行 3 是多送一个用的，跳过")

    print("== kernel 2：从左到右验 ==")
    sampled, num = [None] * (n + 1), 0
    for i, x in enumerate(draft_token):
        lp = target[i][x] - global_lse(t_stats[i])
        lq = draft[i][x] - global_lse(d_stats[i])
        ok = lp > math.log(u[i]) + lq
        sampled[i] = x                                 # 被拒的也先写进去，后面会被盖掉
        print(f"草稿 {x}：ln p = {lp:.2f}，ln u + ln q = {math.log(u[i]) + lq:.2f} →", "接受" if ok else "拒绝")
        if not ok:
            break
        num += 1
    print("sampled", sampled, "num_sampled", num)

    print("== kernel 3：在停下的那一行重抽 ==")
    row = num                                          # 起始行 + 接受了几个
    lt = global_lse(t_stats[row]); ld = global_lse(d_stats[row])
    res = [max(math.exp(a - lt) - math.exp(b - ld), 0) for a, b in zip(target[row], draft[row])]
    logres = [math.log(v) if v > 1e-9 else -INF for v in res]
    noisy = [z if z == -INF else z - math.log(-math.log(w)) for z, w in zip(logres, u_resample)]
    print("行", row + 1, "多出来的部分取对数", [r(v) for v in logres])
    print("加噪声            ", [r(v) for v in noisy])
    blocks = [max((v, b + j) for j, v in enumerate(noisy[b:b + BLOCK])) for b in range(0, V, BLOCK)]
    print("每块最大值", [r(v) for v, _ in blocks], "在词", [i for _, i in blocks])

    print("== kernel 4：比各块，写进输出 ==")
    sampled[num] = max(blocks)[1]
    num += 1
    print("sampled", sampled, "num_sampled", num, "→ 输出", sampled[:num])


if __name__ == "__main__":
    main()
