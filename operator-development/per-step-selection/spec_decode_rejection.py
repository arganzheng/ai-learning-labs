"""投机解码的验证：逐个按 min(1, p/q) 接受，第一个被拒的位置从 max(0, p - q) 重抽。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第八章。例子是 R1，草稿猜了 2 个词。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python spec_decode_rejection.py（无参数；固定了种子，重跑输出不变）

为了能手算，假设目标模型在三个位置的分布不随草稿变化；真实引擎里每个位置的分布是目标模型
在「上文 + 前面的草稿」下算出来的。
"""

import torch

P = torch.tensor([[.08, .28, .04, .40, .15, .05],      # 目标模型，位置 1（就是 R1 那一行）
                  [.10, .40, .10, .10, .20, .10],      # 位置 2
                  [.50, .10, .10, .10, .10, .10]])     # 位置 3：两个都接受时多送的一个
Q = torch.tensor([[.08, .18, .04, .60, .05, .05],      # 草稿模型，位置 1
                  [.10, .10, .50, .10, .10, .10]])     # 位置 2


def residual(p, q):
    r = (p - q).clamp_min(0)
    return r / r.sum()


def verify(p_rows, q_rows, draft, u, pick):
    """u：每个位置一个均匀随机数；pick(dist)：从分布 dist 抽一个词。"""
    out = []
    for i, x in enumerate(draft):
        if u[i] < p_rows[i][x] / q_rows[i][x]:
            out.append(x)                              # 接受，看下一个
        else:
            out.append(pick(residual(p_rows[i], q_rows[i])))
            return out                                 # 第一个被拒：重抽一个，后面作废
    out.append(pick(p_rows[len(draft)]))               # 全部接受：多送一个
    return out


def verify_many(p_rows, q_rows, n, gen):
    """n 次试验一起算，草稿真的从 q 里抽。没有输出的位置填 -1。"""
    draw = lambda dist: torch.multinomial(dist.expand(n, -1), 1, generator=gen)[:, 0]
    k = len(q_rows)
    out = torch.full((n, k + 1), -1)
    alive = torch.ones(n, dtype=torch.bool)
    for i in range(k):
        x = draw(q_rows[i])
        ok = torch.rand(n, generator=gen) < p_rows[i][x] / q_rows[i][x]
        y = draw(residual(p_rows[i], q_rows[i]))
        out[:, i] = torch.where(alive, torch.where(ok, x, y), -1)
        alive &= ok
    out[:, k] = torch.where(alive, draw(p_rows[k]), -1)
    return out


def shared_noise(p, q, n, gen, share):
    """草稿和重抽都用 Gumbel-max。share=True 时两次用同一组噪声。"""
    gumbel = lambda: -torch.log(-torch.log(torch.rand(n, len(p), generator=gen).clamp(1e-12, 1 - 1e-7)))
    g = gumbel()
    x = (q.log() + g).argmax(-1)
    ok = torch.rand(n, generator=gen) < p[x] / q[x]
    y = (residual(p, q).log() + (g if share else gumbel())).argmax(-1)
    return torch.where(ok, x, y)


def freq(t):
    t = t[t >= 0]
    return [round(v, 3) for v in (torch.bincount(t, minlength=6) / len(t)).tolist()]


def main():
    print("== 手算：草稿 [3, 2] ==")
    log = []
    def pick(dist):
        log.append([round(v, 3) for v in dist.tolist()])
        return int(dist.argmax())                      # 演示用：取概率最大的
    for u in ([0.5, 0.7], [0.9, 0.7], [0.5, 0.1]):
        log.clear()
        print("u =", u, "输出", verify(P, Q, [3, 2], u, pick), "最后一个抽自", log[0])

    print("== 50 万次试验 ==")
    out = verify_many(P, Q, 500_000, torch.Generator().manual_seed(0))
    for i in range(3):
        print(f"位置 {i + 1}", int((out[:, i] >= 0).sum()), "次有输出", freq(out[:, i]))
    print("平均每轮输出", round(float((out >= 0).sum(1).double().mean()), 3), "个词")

    print("== 位置 1：草稿和重抽共用噪声 ==")
    print("目标分布", [round(v, 3) for v in P[0].tolist()])
    for share in (False, True):
        got = shared_noise(P[0], Q[0], 1_000_000, torch.Generator().manual_seed(0), share)
        print("共用一组噪声" if share else "各用各的噪声", freq(got))


if __name__ == "__main__":
    main()
