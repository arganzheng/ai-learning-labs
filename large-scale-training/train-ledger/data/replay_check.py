"""train-ledger/data/replay_check.py：杀掉再恢复之后，样本序列是否与不中断时逐个相同。

训练脚本里每个 DP rank 各记一份，每步一行：
    rec = Recorder("ids_uninterrupted", rank)            # 中断再恢复的那一遍换成 "ids_resumed"
    rec.write(batch["sample_id"], batch["tokens"])       # 第二个参数可省；给了就另存 token 的哈希

样本号：Megatron 用采样器产出的整数；torchtitan 用源文档编号，一行跨几篇就带几个。
中断用 kill -9：正常退出可能让预取的数据交付出去，掩盖漏样本的问题。

    python data/replay_check.py check 8                        # 逐 rank 比较，再查同一步里 rank 之间有没有重复
    python data/replay_check.py check 8 --hash                 # 比 token 的哈希：样本号相同、数据被换过也看得出来
    python data/replay_check.py truncate 8 ids_resumed 7       # 恢复之前先截到 checkpoint 的第 7 步，否则重做的步记了两遍
    python data/replay_check.py drop 8 ids_uninterrupted ids_expected 7
                                                               # 去掉第 7 步（从 0 数），得到加 --iterations-to-skip 后应有的序列
    python data/replay_check.py check 8 --a ids_expected       # 再与它比较
"""
import argparse
import hashlib
import os
import sys


class Recorder:
    def __init__(self, prefix, rank):
        self.ids = open(f"{prefix}_rank{rank}.txt", "a", buffering=1)      # 行缓冲：kill -9 也不丢已写的行
        self.sha = open(f"{prefix}_sha_rank{rank}.txt", "a", buffering=1)

    def write(self, sample_ids, tokens=None):
        self.ids.write(" ".join(map(str, sample_ids.flatten().tolist())) + "\n")
        if tokens is not None:
            self.sha.write(hashlib.sha1(tokens.cpu().numpy().tobytes()).hexdigest()[:16] + "\n")


def check(world_size, a="ids_uninterrupted", b="ids_resumed"):
    ok = True
    for r in range(world_size):
        x = open(f"{a}_rank{r}.txt").read().split()
        y = open(f"{b}_rank{r}.txt").read().split()
        if x != y:                                      # 逐项相等才算过
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            print(f"rank {r}: 第 {k} 个样本开始不同: {x[k:k+3]} vs {y[k:k+3]}")
            ok = False
    for s, lines in enumerate(zip(*[open(f"{a}_rank{r}.txt").read().splitlines() for r in range(world_size)])):
        ids = [i for l in lines for i in set(l.split())]  # 先在 rank 内去重：torchtitan 一篇文档可能跨两行
        if len(ids) != len(set(ids)):                    # 同一步里，不同 rank 不该拿到相同的样本
            print(f"step {s}: rank 之间有重复"); ok = False
    return ok


def _rewrite(world_size, src, dst, keep):
    """逐 rank 把 src 里 keep(步号) 为真的行写到 dst，哈希文件一并处理。"""
    for r in range(world_size):
        for part in ("", "_sha"):
            path = f"{src}{part}_rank{r}.txt"
            if not os.path.exists(path):
                continue
            lines = open(path).read().splitlines()
            with open(f"{dst}{part}_rank{r}.txt", "w") as f:
                f.writelines(l + "\n" for s, l in enumerate(lines) if keep(s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("world_size", type=int)
    c.add_argument("--a", default="ids_uninterrupted"); c.add_argument("--b", default="ids_resumed")
    c.add_argument("--hash", action="store_true")
    t = sub.add_parser("truncate"); t.add_argument("world_size", type=int); t.add_argument("prefix")
    t.add_argument("steps", type=int, help="checkpoint 之前已完成的步数")
    d = sub.add_parser("drop"); d.add_argument("world_size", type=int); d.add_argument("src"); d.add_argument("dst")
    d.add_argument("steps", type=int, nargs="+")
    a = ap.parse_args()
    if a.cmd == "check":
        tail = "_sha" if a.hash else ""
        ok = check(a.world_size, a.a + tail, a.b + tail)
        print("OK" if ok else "FAILED")
        sys.exit(not ok)
    if a.cmd == "truncate":
        _rewrite(a.world_size, a.prefix, a.prefix, lambda s: s < a.steps)
    else:
        _rewrite(a.world_size, a.src, a.dst, lambda s: s not in a.steps)
