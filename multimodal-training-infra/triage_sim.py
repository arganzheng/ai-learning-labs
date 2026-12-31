"""《多模态与生成模型训练（10）：配置推导与排障》：三类故障的模拟日志与判别（按公式模拟，不是实测）。
4 个 DP rank × 8 个样本；三图样本 0.320 s、文本样本 0.030 s（TP 2，MFU 0.4）。"""
import random

T_IMG, T_TXT = 0.320, 0.030
RANKS, PER_RANK, STEPS = 4, 8, 12
SYNC = 0.07                      # 梯度 reduce-scatter + 参数 all-gather，不与反向重叠


def simulate(fault, seed=0):
    rng = random.Random(seed)
    log = []                     # 每步每 rank 一条记录
    for step in range(STEPS):
        recs = []
        for r in range(RANKS):
            if fault == "imbalance":             # 各 rank 从自己的区间里抽：图文样本数随机
                n = sum(rng.random() < 0.5 for _ in range(PER_RANK))
            else:                                # 一图一文配对：每 rank 4 个
                n = 4
            compute = n * T_IMG + (PER_RANK - n) * T_TXT
            if fault == "straggler" and r == 2:
                compute *= 1.15                  # 一张降频的卡
            wait_data = 0.0
            if fault == "dataloader" and step % 2 == 1:
                wait_data = 4 * T_IMG + 4 * T_TXT    # W = 2，每 2 步空一步
            recs.append(dict(step=step, rank=r, n_img=3 * n,
                             data=wait_data, compute=compute))
        t_ready = max(x["data"] + x["compute"] for x in recs)
        for x in recs:                           # 快的 rank 在梯度同步处等最慢的
            x["sync_wait"] = t_ready - x["data"] - x["compute"]
            x["step_time"] = t_ready + SYNC
        log.extend(recs)
    return log


def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb)


def triage(log):
    steps = sorted({x["step"] for x in log})
    by_step = [[x for x in log if x["step"] == s] for s in steps]
    data_frac = sum(min(x["data"] for x in g) / g[0]["step_time"]
                    for g in by_step) / len(by_step)
    spread = 0.0
    for g in by_step:
        hi = max(x["compute"] for x in g)
        lo = min(x["compute"] for x in g)
        spread += (hi - lo) / hi / len(by_step)
    slowest = [max(g, key=lambda x: x["compute"])["rank"] for g in by_step]
    same_rank = max(slowest.count(r) for r in set(slowest)) / len(slowest)
    c = corr([x["compute"] for x in log], [x["n_img"] for x in log])
    if data_frac > 0.05:
        verdict = "数据加载跟不上：所有 rank 同时等数据"
    elif spread < 0.05:
        verdict = "各 rank 一样忙：瓶颈不在数据与负载均衡"
    elif same_rank > 0.8 and c < 0.5:
        verdict = f"慢卡：rank {slowest[0]} 总是最慢，与样本形状无关"
    else:
        verdict = "负载不均：最慢的 rank 每步不同，计算时间跟着图像数走"
    return dict(data_frac=round(data_frac, 3), spread=round(spread, 3),
                same_rank=round(same_rank, 2), corr_img=round(c, 2), verdict=verdict)


if __name__ == "__main__":
    for fault in ["none", "dataloader", "imbalance", "straggler"]:
        print(fault, triage(simulate(fault)))
