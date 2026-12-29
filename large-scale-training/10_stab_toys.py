"""《训练稳定性》《训练数据管线》：spike / logit / bf16 / packing / resume 实测。

全部 CPU 单进程；打印真实测量值，不为凑结论调参。
    spike   2 层 d=64 小模型 300 步，step 150–155 注入坏 batch（均匀随机的 token），三种处置对照：
            不处理；回退到 step 140 不跳过；回退到 step 140 并跳过坏窗口
    logit   单层注意力高 LR，带 / 不带 QK-LayerNorm，逐步 max|logit|
    bf16    1.0 上累加 1 万次 1e-3：bf16 累加器 vs fp32 累加器
    packing 长尾序列长采样（固定 seed）：pad-to-max vs 贪心装进 4096 的利用率，
            并打印一条打包行的 cu_seqlens / position_ids
    resume  (a) Megatron 式整数位置重启（index sampler）
            (b) 迭代器状态式（按 torchtitan v0.5.0 / Grain 的规则写的纯 Python 小模型，不依赖 grain）：
                每 rank 切片 + 打包残余 + 预取队列，恢复、换 seed、换 DP 各试一次
"""
import collections
import copy
import json
import math
import os
import random
import sys

import torch
import torch.nn as nn

OUT_DIR = os.path.join(os.path.dirname(__file__), "expected")


# ---------------------------------------------------------------- spike ----

V, S, D, LAYERS, HEADS = 128, 32, 64, 2, 4
STEPS, BAD0, BAD1, CKPT_STEP = 300, 150, 156, 140


def _make_model(seed=0):
    torch.manual_seed(seed)
    emb = nn.Embedding(V, D)
    layer = nn.TransformerEncoderLayer(
        d_model=D, nhead=HEADS, dim_feedforward=4 * D, dropout=0.0,
        batch_first=True, norm_first=True)
    enc = nn.TransformerEncoder(layer, num_layers=LAYERS)
    head = nn.Linear(D, V, bias=False)
    return nn.ModuleDict({"emb": emb, "enc": enc, "head": head})


def _batch(step, bad=False, bs=8):
    g = torch.Generator().manual_seed(10_000 + step)
    if bad:
        # 坏 batch：均匀随机的 token，像编码错误的乱码
        g.manual_seed(99_000 + step)
        x = torch.randint(0, V, (bs, S), generator=g)
    else:
        # 可学数据：x[i+1] = (x[i]*7+3) % V 的确定性链，起点随机
        x0 = torch.randint(0, V, (bs, 1), generator=g)
        x = torch.empty(bs, S, dtype=torch.long)
        x[:, 0] = x0[:, 0]
        for i in range(1, S):
            x[:, i] = (x[:, i - 1] * 7 + 3) % V
    return x[:, :-1], x[:, 1:]


def _causal_mask(s):
    return torch.triu(torch.full((s, s), float("-inf")), diagonal=1)


def _spike_run(steps, ckpt=None, skip=(), save_at=None, seed=0):
    """跑给定的步；ckpt 给了就从它恢复。返回 {step: (loss, 裁剪前 grad norm)} 与 save_at 处的 checkpoint。"""
    model = _make_model(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    if ckpt:
        model.load_state_dict(ckpt[0])
        opt.load_state_dict(ckpt[1])
    mask, curve, saved = _causal_mask(S - 1), {}, None
    for step in steps:
        if step == save_at:
            saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
        if step in skip:
            continue
        x, y = _batch(step, bad=BAD0 <= step < BAD1)
        logits = model["head"](model["enc"](model["emb"](x), mask=mask))
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        curve[step] = (loss.item(), gn)
    return curve, saved


def cmd_spike():
    torch.set_num_threads(4)
    bad = range(BAD0, BAD1)
    run1, ckpt = _spike_run(range(STEPS), save_at=CKPT_STEP)
    run2, _ = _spike_run(range(CKPT_STEP, STEPS), ckpt, skip=bad)
    run3, _ = _spike_run(range(CKPT_STEP, STEPS), ckpt)
    print(f"小模型：2 层 d={D}，V={V}，Adam lr=1e-3，裁剪到 1.0，{STEPS} 步；step {BAD0}–{BAD1 - 1} 是均匀随机 token")
    print(f"step {CKPT_STEP} 存了 checkpoint（模型 + 优化器）\n")
    print(" step   不处理: loss  grad norm   只回退: loss  grad norm   回退并跳过: loss  grad norm")
    for s in (140, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 160, 165, 170, 180, 200, 220, 250, 299):
        cells = [f"{r[s][0]:7.3f} {r[s][1]:9.2f}" if s in r else "   （不训练）    " for r in (run1, run3, run2)]
        print(f"  {s:3d}       " + "         ".join(cells) + ("   <- 坏 batch" if s in bad else ""))
    med = sorted(run1[s][1] for s in range(100, BAD0))[(BAD0 - 100) // 2]
    print(f"\n不处理：step 100–149 的 grad norm 中位数 {med:.3f}，坏窗口内最大 {max(run1[s][1] for s in bad):.2f}")
    print(f"回退并跳过：step {BAD1} 起 loss 最大 {max(v[0] for s, v in run2.items() if s >= BAD1):.3f}")
    with open(os.path.join(OUT_DIR, "10_stab_spike_curve.json"), "w") as f:
        json.dump({"run1": run1, "run2": run2, "run3": run3, "bad": [BAD0, BAD1], "ckpt": CKPT_STEP}, f)


# ---------------------------------------------------------------- logit ----

class Attn(nn.Module):
    def __init__(self, qk_ln=False):
        super().__init__()
        self.wq, self.wk, self.wv = (nn.Linear(D, D, bias=False) for _ in range(3))
        self.wo = nn.Linear(D, D, bias=False)
        self.emb = nn.Embedding(64, D)
        self.head = nn.Linear(D, 64)
        self.lnq = nn.LayerNorm(D) if qk_ln else None
        self.lnk = nn.LayerNorm(D) if qk_ln else None

    def qk(self, x):
        q, k = self.wq(x), self.wk(x)
        if self.lnq is not None:
            q, k = self.lnq(q), self.lnk(k)
        return q, k

    def forward(self, x):
        x = self.emb(x)
        q, k = self.qk(x)
        v = self.wv(x)
        scores = q @ k.transpose(-1, -2) / math.sqrt(D)
        out = self.wo(scores.softmax(-1) @ v)
        return self.head(out), scores


def cmd_logit():
    """induction 任务：序列末尾重复一个早先的 token，目标是它当时后面的那个
    token。要解对，最后一个位置的注意力必须尖到命中位置——奖励 peaky
    attention，logit 增长的机制（‖Wq‖·‖Wk‖ 随训练增大）才可能显出来。"""
    V2, S2, STEPS, LR = 64, 16, 800, 0.02
    out = {}
    for qk_ln in (False, True):
        torch.manual_seed(2)
        attn = Attn(qk_ln=qk_ln)
        opt = torch.optim.Adam(attn.parameters(), lr=LR, weight_decay=0)
        maxes, wnorms = [], []
        for step in range(STEPS):
            g = torch.Generator().manual_seed(step)
            x = torch.randint(0, V2, (8, S2), generator=g)
            j = int(torch.randint(2, S2 - 2, (1,), generator=g))
            x[:, -1] = x[:, j]                      # 末位重复第 j 个 token
            y = x[:, j + 1]                         # 目标 = 它当时的下一个
            logits, _ = attn(x)
            loss = nn.functional.cross_entropy(logits[:, -1], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 10 == 0 or step == STEPS - 1:
                with torch.no_grad():
                    q, k = attn.qk(attn.emb(x))
                    mx = (q @ k.transpose(-1, -2) / math.sqrt(D)).abs().max().item()
                    wn = (attn.wq.weight.norm() * attn.wk.weight.norm()).item()
                maxes.append((step, mx))
                wnorms.append((step, wn))
        out[qk_ln] = {"logit": maxes, "wnorm": wnorms}
        fin_loss = loss.item()
    print("单层注意力 + head，induction 任务（末位重复早先 token，预测其后 token）")
    print(f"Adam lr={LR} 无 weight decay，{STEPS} 步，最终 loss "
          f"{'带 QK-LN' if qk_ln else '不带'}: {fin_loss:.3f}")
    print("step    不带: logit  ‖Wq‖‖Wk‖      带: logit  ‖Wq‖‖Wk‖")
    sel = [0, 5, 10, 20, 40, 79, 80]
    for i in sel:
        s0 = out[False]["logit"][i]
        s1 = out[True]["logit"][i]
        w0 = out[False]["wnorm"][i]
        w1 = out[True]["wnorm"][i]
        print(f" {s0[0]:4d}   {s0[1]:8.2f}  {w0[1]:8.2f}      {s1[1]:8.2f}  {w1[1]:8.2f}")
    with open(os.path.join(OUT_DIR, "10_stab_logit_curve.json"), "w") as f:
        json.dump(out, f)


# ----------------------------------------------------------------- bf16 ----

def cmd_bf16():
    n, delta = 10_000, 1e-3
    acc16 = torch.tensor(1.0, dtype=torch.bfloat16)
    for _ in range(n):
        acc16 = acc16 + torch.tensor(delta, dtype=torch.bfloat16)
    acc32 = torch.tensor(1.0, dtype=torch.float32)
    for _ in range(n):
        acc32 = acc32 + torch.tensor(delta, dtype=torch.float32)
    # fp32 累加器最后转 bf16 存（精度纪律的折中点）
    print(f"真值         1.0 + {n}×{delta} = {1 + n * delta:.4f}")
    print(f"bf16 累加器  逐次加           = {acc16.item():.4f}")
    print(f"fp32 累加器  逐次加           = {acc32.item():.4f}")
    print(f"fp32 加完再转 bf16            = "
          f"{acc32.to(torch.bfloat16).item():.4f}")


# --------------------------------------------------------------- packing ----

def cmd_packing():
    import random
    rng = random.Random(0)
    CAP, N = 4096, 12
    lens = sorted((max(64, int(rng.lognormvariate(6.2, 0.9))) for _ in range(N)),
                  reverse=True)
    lens = [min(l, 3500) for l in lens]
    # pad-to-max
    mx = max(lens)
    pad_used, pad_tokens = N * mx, sum(lens)
    # 贪心 first-fit decreasing 装进 CAP
    bins = []
    for l in lens:
        for b in bins:
            if sum(b) + l <= CAP:
                b.append(l)
                break
        else:
            bins.append([l])
    pack_used = len(bins) * CAP
    print(f"{N} 条序列（长尾分布，seed=0），容量 {CAP}：{lens}")
    print(f"pad-to-max({mx})：占用 {pad_used} token 位，利用率 "
          f"{pad_tokens / pad_used * 100:.1f}%")
    print(f"贪心打包 {len(bins)} 行：占用 {pack_used} token 位，利用率 "
          f"{pad_tokens / pack_used * 100:.1f}%")
    for i, b in enumerate(bins):
        print(f"  行 {i}: {b}  共 {sum(b)} token（pad {CAP - sum(b)}）")
    # 一条打包行的 cu_seqlens / position_ids
    row = bins[0]
    cu = [0]
    pos = []
    for l in row:
        cu.append(cu[-1] + l)
        pos.extend(range(l))
    print(f"\n行 0 的 cu_seqlens = {cu}")
    print(f"行 0 的 position_ids 首尾 = {pos[:3]} ... {pos[-3:]}")
    with open(os.path.join(OUT_DIR, "10_stab_packing.json"), "w") as f:
        json.dump({"lens": lens, "bins": bins, "cap": CAP,
                   "pad_used": pad_used, "pack_used": pack_used}, f)


# ---------------------------------------------------------------- resume ----

def cmd_resume():
    print("(a) Megatron 式：位置 = 已消费样本整数")
    total, mbs, dp = 96, 2, 4
    B = mbs * dp
    ids = list(range(total))
    crash_step, resume_at = 7, None
    full = [ids[s * B:(s + 1) * B] for s in range(total // B)]
    run1 = full[:crash_step] + full[crash_step:]
    # 中断在第 7 步后（已消费 7*B=56 个样本），重启从 consumed=56 继续
    consumed = crash_step * B
    run2 = full[:crash_step] + [ids[i:i + B]
                                for i in range(consumed, total, B)]
    same = run1 == run2
    print(f"  total={total}, mbs={mbs}, dp={dp}, B={B}，第 {crash_step} 步后中断")
    print(f"  consumed_train_samples={consumed} → sampler range({consumed},{total})")
    print(f"  恢复后第 1 个 batch = {run2[crash_step]}")
    print(f"  与不中断的第 {crash_step} 步 batch {run1[crash_step]} 相同: {same}")
    print("\n(b) 迭代器状态式：每 rank 切片 → 打包 → 预取队列")
    _resume_iterator_state()


class RankLoader:
    """一个 DP rank 的加载器：打乱文档 → 取本 rank 的连续切片 → 拼成定长行 → 预取。

    状态只记「读到切片里第几篇、这篇用掉了多少 token」，残余 token 不存，恢复时重读那一篇。
    预取队列里每一行都带着「交付它之后」的状态，行被取走时状态才生效。
    """

    def __init__(self, doc_lens, rank, dp, row_len=8, seed=42, prefetch=2):
        order = list(range(len(doc_lens)))
        random.Random(seed).shuffle(order)
        base, extra = divmod(len(order), dp)
        start = rank * base + min(rank, extra)
        self.docs = order[start:start + base + (rank < extra)]
        self.lens, self.rank, self.dp = doc_lens, rank, dp
        self.row_len, self.prefetch = row_len, prefetch
        self.produced = {"next_index": 0, "offset": 0}   # 后台读到哪
        self.delivered = dict(self.produced)             # 训练取到哪
        self.queue = collections.deque()

    def _make_row(self):
        i, off, row, need = self.produced["next_index"], self.produced["offset"], [], self.row_len
        while need:
            doc = self.docs[i % len(self.docs)]          # repeat：读完一遍接着读
            take = min(need, self.lens[doc] - off)
            row.append((doc, off, off + take))
            need, off = need - take, off + take
            if off == self.lens[doc]:
                i, off = i + 1, 0
        self.produced = {"next_index": i, "offset": off}
        return row

    def __next__(self):
        while len(self.queue) < self.prefetch + 1:
            row = self._make_row()
            self.queue.append((row, dict(self.produced)))
        row, self.delivered = self.queue.popleft()
        return row

    def state_dict(self):
        return {"version": 1, "dp_world_size": self.dp, f"dp_rank_{self.rank}": dict(self.delivered)}

    def load_state_dict(self, sd):
        if sd["dp_world_size"] != self.dp:
            raise ValueError(f"DP {sd['dp_world_size']} → {self.dp}：拒绝恢复")
        self.produced = dict(sd[f"dp_rank_{self.rank}"])
        self.delivered = dict(self.produced)
        self.queue.clear()


def _fmt(row):
    return " ".join(f"d{d}[{a}:{b}]" for d, a, b in row)


def _resume_iterator_state():
    lens = [random.Random(100 + i).randint(3, 12) for i in range(20)]
    ref = RankLoader(lens, rank=0, dp=2)
    print(f"  20 篇文档，dp=2，每行 8 个 token；rank 0 的切片 = {ref.docs}")
    print(f"  各篇长度 = {[lens[d] for d in ref.docs]}")
    rows = [next(ref) for _ in range(8)]

    live = RankLoader(lens, rank=0, dp=2)
    for s in range(3):
        print(f"  第 {s} 步的行 = {_fmt(next(live))}")
    sd = live.state_dict()
    print(f"  第 2 步后 state_dict = {sd}")
    print(f"  此时后台已读到 {live.produced}，队列里 {len(live.queue)} 行未交付")

    new = RankLoader(lens, rank=0, dp=2)
    new.load_state_dict(sd)
    got = [next(new) for _ in range(5)]
    print(f"  恢复后第 1 行 = {_fmt(got[0])}")
    print(f"  恢复后 5 行与不中断相同: {got == rows[3:8]}")

    wrong = dict(sd, dp_rank_0=dict(live.produced))
    skip = RankLoader(lens, rank=0, dp=2)
    skip.load_state_dict(wrong)
    print(f"  若误存「后台读到哪」：恢复后第 1 行等于原来的第 {rows.index(next(skip))} 步，漏掉 {len(live.queue)} 行")

    other = RankLoader(lens, rank=0, dp=2, seed=43)
    other.load_state_dict(sd)
    row = next(other)
    print(f"  换 seed 恢复：不报错，第 1 行 = {_fmt(row)}，与原来相同: {row == rows[3]}")

    # 换 DP：先看校验，再看绕过校验会怎样
    try:
        RankLoader(lens, rank=0, dp=4).load_state_dict(sd)
    except ValueError as e:
        print(f"  换 DP 恢复：ValueError: {e}")
    seen, plan = set(), {}
    for r in range(2):                                    # dp=2 时前 3 步读过的文档
        ld = RankLoader(lens, rank=r, dp=2)
        for _ in range(3):
            seen |= {d for d, _, _ in next(ld)}
        plan[r] = ld.delivered["next_index"]
    again, skipped = set(), set()
    for r in range(4):                                    # 硬把下标搬到 dp=4 的切片上
        ld = RankLoader(lens, rank=r, dp=4)
        k = plan[r % 2]
        skipped |= set(ld.docs[:k]) - seen
        again |= set(ld.docs[k:]) & seen
    print(f"  若绕过校验、把下标 {plan} 照搬到 dp=4：没读过却被跳过 {sorted(skipped)}，读过又要再读 {sorted(again)}")


# -------------------------------------------------------------------- main --

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cmds = {"spike": cmd_spike, "logit": cmd_logit,
            "bf16": cmd_bf16, "packing": cmd_packing, "resume": cmd_resume}
    if which == "all":
        for name, fn in cmds.items():
            print(f"===== {name} =====")
            fn()
            print()
    else:
        cmds[which]()


if __name__ == "__main__":
    main()
