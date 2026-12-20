"""投机解码的验证：逐个按 min(1, p/q) 接受，第一个被拒的位置从 (p - q)+ 归一化后重采样。

对应文章《算子开发（10）：采样算子——每步按请求选实现》第七章。
依赖：torch（CPU 即可，在 PyTorch 2.2.2 上运行过）+ 标准库。
运行：python spec_decode_rejection.py（无参数；固定了种子，重跑输出不变）

例子里假设目标模型在各位置的分布 p1、p2、p3 不随草稿 token 变化，只为了能手算；
真实引擎里每个位置的 p 是目标模型在「上下文 + 前面的草稿 token」下算出来的。
每一段的打印语句和文章里对应代码块的调用代码逐字相同。
"""

import torch


# ---------- 第七章第 2 节：一个请求的验证（逐位置循环） ----------
def verify_one(p_rows, q_rows, draft, u_accept, resample):
    """p_rows: [k+1, V] 目标分布；q_rows: [k, V] 草稿分布；draft: k 个草稿 token。

    u_accept[i]：第 i 个位置的均匀随机数；resample(dist)：从分布 dist 抽一个 token。
    返回这一步输出的 token 列表（长度 1 到 k+1）。
    """
    out = []
    k = len(draft)
    for i in range(k):
        x = draft[i]
        p, q = p_rows[i][x], q_rows[i][x]
        if u_accept[i] < min(1.0, p / q):
            out.append(x)                                  # 接受，看下一个
            continue
        residual = (p_rows[i] - q_rows[i]).clamp_min(0)   # 第一个被拒的位置
        out.append(resample(residual / residual.sum()))
        return out                                         # 后面的草稿全部作废
    out.append(resample(p_rows[k]))                        # 全部接受：多送一个
    return out


# ---------- 第七章第 2 节：大量重复，向量化 ----------
def verify_batch(p_rows, q_rows, n_trials, gen):
    """每次试验：草稿从 q 抽 k 个 token，再按上面的规则验证。

    返回 [n_trials, k+1] 的输出（没有输出的位置填 -1）和每次输出的个数。
    """
    k, V = q_rows.shape
    out = torch.full((n_trials, k + 1), -1, dtype=torch.long)
    alive = torch.ones(n_trials, dtype=torch.bool)        # 前面都接受了
    for i in range(k):
        x = torch.multinomial(q_rows[i].expand(n_trials, V), 1, True, generator=gen)[:, 0]
        ratio = (p_rows[i][x] / q_rows[i][x]).clamp(max=1.0)
        u = torch.rand(n_trials, generator=gen)
        acc = alive & (u < ratio)
        rej = alive & ~acc
        residual = (p_rows[i] - q_rows[i]).clamp_min(0)
        y = torch.multinomial((residual / residual.sum()).expand(n_trials, V), 1, True,
                              generator=gen)[:, 0]
        out[acc, i] = x[acc]
        out[rej, i] = y[rej]
        alive = acc
    bonus = torch.multinomial(p_rows[k].expand(n_trials, V), 1, True, generator=gen)[:, 0]
    out[alive, k] = bonus[alive]
    return out, (out >= 0).sum(dim=1)


def main():
    p_rows = torch.tensor([[0.5, 0.3, 0.1, 0.1],      # p1：位置 1 的目标分布
                           [0.2, 0.4, 0.3, 0.1],      # p2
                           [0.25, 0.25, 0.25, 0.25]]) # p3：两个都接受时的 bonus
    q_rows = torch.tensor([[0.6, 0.2, 0.1, 0.1],      # q1：草稿在位置 1 的分布
                           [0.1, 0.2, 0.6, 0.1]])     # q2

    print("== 第七章第 2 节：手算例子 ==")
    picked = []
    def resample(dist):
        picked.append([round(v, 4) for v in dist.tolist()])
        return int(torch.argmax(dist))                # 演示用：取概率最大的
    print(verify_one(p_rows, q_rows, [0, 2], [0.4, 0.7], resample), picked)
    picked.clear()
    print(verify_one(p_rows, q_rows, [0, 2], [0.9, 0.7], resample), picked)
    picked.clear()
    print(verify_one(p_rows, q_rows, [0, 2], [0.4, 0.3], resample), picked)

    print("== 第七章第 2 节：50 万次试验的频率 ==")
    N = 500_000
    out, n_out = verify_batch(p_rows, q_rows, N, torch.Generator().manual_seed(0))
    for i in range(3):
        col = out[:, i]
        col = col[col >= 0]
        freq = torch.bincount(col, minlength=4).double() / col.numel()
        print(i + 1, col.numel(), [round(v, 4) for v in freq.tolist()])
    print("平均每步输出", round(float(n_out.double().mean()), 4), "个 token")


if __name__ == "__main__":
    main()
