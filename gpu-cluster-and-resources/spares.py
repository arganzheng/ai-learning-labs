"""《集群可靠性：一台 GPU 节点从验收到退役》的三笔账：备几台节点、熔断的上限、开训前检查的开销。

文章：https://arganzheng.life/cluster-reliability-gpu-node-lifecycle.html
只用标准库。用法：
    python spares.py                                  # 复现文中的全部数字
    python spares.py --nodes 256 --rate 2.34 --swap-hours 48   # 换成自己集群的数
"""
import argparse
from math import exp, factorial

# ---- 公开数字 ----
RATE_HIGH, RATE_LOW = 6.50, 2.34    # 每千节点·天的故障次数，Meta 两个研究集群（arXiv 2410.21680）
# 单次耗时（秒）与来源见文章第三章第 4 节
CHECKS = [("dcgmi diag -r 2", 10.5 * 60), ("多机 all_reduce", 30), ("单机 all_reduce", 5), ("dcgmi diag -r 1", 2.5)]

# ---- 假设 ----
NODES, GPUS = 128, 512              # 128 台节点；一个 512 卡的任务
REBOOT_SHARE = 0.8                  # 80% 的故障重启加复验就能解决，其余要换件


def spares(nodes, fails_per_1000_node_days, mix, target):
    """与文中的代码相同：mix 是 [(占比, 离开小时数), ...]，target 是「备机够用」的概率。"""
    per_day = nodes * fails_per_1000_node_days / 1000          # 每天有几台节点离开资源池
    days_out = sum(share * hours for share, hours in mix) / 24  # 平均一次离开几天
    mean = per_day * days_out                                   # 平均有几台不在资源池里
    k, p = 0, exp(-mean)
    while p < target:                                           # 泊松分布累加到目标概率
        k += 1
        p += exp(-mean) * mean**k / factorial(k)
    return per_day, days_out, mean, k, p


def two_or_more(mean):
    """泊松分布下至少发生两次的概率。"""
    return 1 - exp(-mean) * (1 + mean)


def mix_of(reboot_hours, swap_hours):
    return [(REBOOT_SHARE, reboot_hours), (1 - REBOOT_SHARE, swap_hours)]


def show(label, nodes, rate, reboot_hours, swap_hours, target):
    per_day, days_out, mean, k, p = spares(nodes, rate, mix_of(reboot_hours, swap_hours), target)
    print(f"  {label}：每天 {per_day:.2f} 次，每次离开 {days_out:.2f} 天，平均缺 {mean:.2f} 台，备 {k} 台（把握 {p:.1%}）")


def article():
    print(f"[1] 要备几台节点（{NODES} 台，95% 的把握）")
    show("基准：重启 1 小时，换件 5 天", NODES, RATE_HIGH, 1, 120, 0.95)
    show("重启类等人处理，12 小时    ", NODES, RATE_HIGH, 12, 120, 0.95)
    show("换件缩短到 2 天            ", NODES, RATE_HIGH, 1, 48, 0.95)
    show("换件拖到 14 天             ", NODES, RATE_HIGH, 1, 336, 0.95)
    show("基准，故障率取 2.34        ", NODES, RATE_LOW, 1, 120, 0.95)
    swap = 0.2 * 120
    print(f"  换件占离开时间的 {swap / (0.8 * 1 + swap):.0%}")

    mean5 = NODES * RATE_HIGH / 1000 / (24 * 60 / 5)
    print("[2] 熔断的上限：5 分钟内坏几台算正常")
    print(f"  5 分钟平均 {mean5:.4f} 次故障，至少 2 台各自独立坏掉的概率 {two_or_more(mean5):.1e}")

    print(f"[3] 开训前检查：{GPUS} 张卡每次启动要花的卡时")
    for name, seconds in CHECKS:
        print(f"  {name}：{seconds:g} 秒，{seconds * GPUS / 3600:.1f} 卡时")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="由故障率和离开时间算备机数；不带参数时复现文中的数字")
    ap.add_argument("--nodes", type=int, help="集群的节点数")
    ap.add_argument("--rate", type=float, default=RATE_HIGH, help="每千节点·天的故障次数，默认 %(default)s")
    ap.add_argument("--reboot-hours", type=float, default=1, help="重启加复验要几小时，默认 %(default)s")
    ap.add_argument("--swap-hours", type=float, default=120, help="换件要几小时，默认 %(default)s")
    ap.add_argument("--target", type=float, default=0.95, help="备机够用的概率，默认 %(default)s")
    a = ap.parse_args()
    if a.nodes:
        show(f"{a.nodes} 台节点", a.nodes, a.rate, a.reboot_hours, a.swap_hours, a.target)
    else:
        article()
