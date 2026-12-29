"""《交付给训练》的配套脚本：tokenize 吞吐、分片与读取的账、DP 64 → 56 时整数位置怎样重新分、
改混合权重后旧位置指向哪里。

第 1 段要 transformers（与 02 同一个虚拟环境）；其余只用标准库。
用法：python 04_delivery.py survivors.jsonl
"""
import json, os, sys, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"   # 单线程：fast tokenizer 的批量编码默认多线程
os.environ["RAYON_NUM_THREADS"] = "1"

# ---------- 1. tokenize 吞吐（GPT-2 tokenizer，全文不截断，单进程） ----------
print("== 1. tokenize 吞吐 ==")
docs = [json.loads(l)["text"] for l in open(sys.argv[1])] * 10   # 77 篇重复 10 遍，计时更稳
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**9                    # 只数 token，不截断
    tok(docs[:5])                                   # 预热
    best = None
    for _ in range(3):
        t0 = time.perf_counter(); ids = [tok(d)["input_ids"] for d in docs]; dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    n_tok = sum(len(x) for x in ids)
    TOK_PER_S = n_tok / best
    print(f"{len(docs)} 篇、{n_tok:,} 个 GPT-2 token，最快一次 {best:.3f} s → 每核每秒 {TOK_PER_S:,.0f} token")
except ImportError:
    TOK_PER_S = None
    print("没装 transformers，跳过")

# ---------- 2. 分片与读取的账 ----------
print("\n== 2. 分片与读取的账 ==")
SRC = {"web": 212.6e9, "edu": 20.9e9, "synth": 28.8e9}   # token；见 00_ledger.py，假设换成目标 tokenizer 后数量不变
total = sum(SRC.values())
B_TOK = 4                                                # 词表 > 65500 时 Megatron 用 int32
print(f"三份合计 {total/1e9:.1f}B token × {B_TOK} B = {total*B_TOK/1e12:.2f} TB 的 .bin")
if TOK_PER_S:
    ch = total / TOK_PER_S / 3600
    print(f"tokenize：{total/1e9:.1f}B ÷ {TOK_PER_S:,.0f} token/s/核 = {ch:,.0f} 核·小时；2496 核 {ch/2496:.1f} 小时")
for mib in (64, 256, 1024, 4096):
    print(f"  每片 {mib:>4} MiB：{total*B_TOK/(mib*2**20):>6,.0f} 片")
# 训练端：8B 模型、64 张 H100、MFU 40%（假设）
P, GPUS, MFU, PEAK, SEQ = 8e9, 64, 0.40, 989e12, 8192
tps = GPUS * PEAK * MFU / (6 * P)
sps = tps / SEQ
print(f"训练吞吐：64 × 989 TFLOPS × 40% ÷ (6 × 8e9) = {tps:,.0f} token/s，{sps:.1f} 个 {SEQ} token 的样本/s")
print(f"  需要的读带宽：{tps*B_TOK/1e6:.1f} MB/s（全部 rank 合计）")
# Megatron 从对象存储读 .bin：_S3BinReader 每个 reader 只缓存一块（bin_chunk_nbytes，默认 256 MiB），
# 不命中就用一次 Range 请求取下包含这段字节的那一块。gpt_dataset.py 对一个样本里的每篇文档各调一次
# dataset.get；document_index 打乱过（_build_document_index 里的 shuffle），同一样本的几篇在 .bin 里不相邻。
# 一个 SEQ+1 token 的样本平均跨 (SEQ+1)/每篇平均 token + 1 篇（推算：按平均篇长，不看篇长分布）。
FW_DOCS, EDU_DOCS = 275_924_241, 19_983_600                           # 与 00_ledger.py 相同
EDU_TOK = 61_337_371_523 / (624_181_992_764 / 212.6e9)                 # 按 Parquet 字节比推算，同 00_ledger.py
AVG = {"web": 212.6e9 / FW_DOCS, "edu": EDU_TOK / EDU_DOCS, "synth": 28.8e9 / (EDU_DOCS * 4)}
need = SEQ * B_TOK                                                     # 一个样本真正要的字节
print("  Megatron 对象存储读取：一个样本里每篇文档各发一次 Range 请求（每个 reader 只缓存一块，文档顺序已打乱）")
for k, a in AVG.items():
    print(f"    {k:<5} 每篇平均 {a:,.0f} token → 每个样本约 {(SEQ+1)/a + 1:.1f} 篇")
gets = (SEQ + 1) / AVG["web"] + 1                                      # 以 web 为例
rps = sps * gets
print(f"  以 web 为例：每秒 {sps:.1f} 个样本 × {gets:.1f} 篇 = {rps:,.0f} 次请求")
for nb, name in ((256 * 2**20, "256 MiB"), (2**20, "1 MiB"), (64 * 2**10, "64 KiB")):   # 256 MiB 是默认值
    bw = rps * nb
    unit = f"{bw/2**30:,.0f} GiB/s" if bw >= 2**30 else f"{bw/2**20:,.0f} MiB/s"
    print(f"  bin_chunk_nbytes = {name:>7}：{unit:>9}，是需要量的 {gets*nb/need:,.0f} 倍")
# .idx：每篇文档一个序列，int32 长度 + int64 指针 + int64 文档下标（indexed_dataset.py 的写法）
DOCS = {"web": 276e6, "edu": 19.98e6, "synth": 19.98e6 * 4}
for k, n in DOCS.items():
    print(f"  {k:<5} .idx：{n/1e6:,.0f}M 篇 × 20 B = {n*20/1e9:.1f} GB")
print(f"  一台 128 核的机器 tokenize 全部：{total/TOK_PER_S/3600/128:.1f} 小时" if TOK_PER_S else "")

# ---------- 3. Megatron 的整数位置：DP 64 → 56 ----------
print("\n== 3. Megatron 的整数位置：DP 64 → 56 ==")
def megatron_global_step(consumed, gbs, mbs, dp):
    """按 MegatronPretrainingSampler 的切法，返回 {rank: [样本号...]}，覆盖一个 global batch。"""
    out = {r: [] for r in range(dp)}
    mb_dp = mbs * dp
    assert gbs % mb_dp == 0, f"global batch {gbs} 不能被 {mbs} × {dp} 整除"
    for k in range(gbs // mb_dp):                    # 梯度累积的每个 micro step
        base = consumed + k * mb_dp
        for r in range(dp):
            out[r] += list(range(base + r * mbs, base + (r + 1) * mbs))
    return out
GBS, MBS, STEP = 896, 2, 1000
C = STEP * GBS
for dp in (64, 56):
    m = megatron_global_step(C, GBS, MBS, dp)
    allids = sorted(i for v in m.values() for i in v)
    assert allids == list(range(C, C + GBS))
    print(f"DP {dp}：每步 {GBS // (MBS * dp)} 个 micro batch，每个 rank {len(m[0])} 个样本")
    print(f"  rank 0  拿 {m[0][:4]} …")
    print(f"  rank {dp-1} 拿 {m[dp-1][:4]} …")
    print(f"  全部 rank 合起来正好是 [{C}, {C+GBS})")
try:
    megatron_global_step(C, 1024, MBS, 56)
except AssertionError as e:
    print(f"global batch 改成 1024：{e}")
# 缩小 8 倍画图用：DP 8 → 7，GBS 56，MBS 1
print("画图用（缩小 8 倍：DP 8 → 7，global batch 56，micro batch 1，第 1000 步）：")
for dp in (8, 7):
    m = megatron_global_step(1000 * 56, 56, 1, dp)
    print(f"  DP {dp}:", {r: [i - 56000 for i in v] for r, v in m.items()})

# ---------- 4. 混合索引：改权重之后 ----------
print("\n== 4. Megatron 的混合索引：改权重之后旧位置指向哪里 ==")
def blending(weights, size):
    """megatron/core/datasets/helpers.cpp 的 build_blending_indices，逐行照写。"""
    cur = [0] * len(weights); di, dsi = [], []
    for i in range(size):
        x = max(float(i), 1.0)
        j = max(range(len(weights)), key=lambda d: (weights[d] * x - cur[d], -d))
        di.append(j); dsi.append(cur[j]); cur[j] += 1
    return di, dsi
W1 = [0.60, 0.25, 0.15]                  # web / edu / synth（设定）
di, dsi = blending(W1, 20)
print("权重 0.60 / 0.25 / 0.15 的前 20 个样本来自：", "".join("WES"[d] for d in di))
N = 200_000                              # 第 C 个样本之前（缩小：每步 896 × 约 223 步）
di1, _ = blending(W1, N)
used1 = [di1.count(d) for d in range(3)]
W2 = [0.55, 0.20, 0.15, 0.10]            # 加一份新的合成数据
di2, _ = blending(W2, N)
used2 = [di2.count(d) for d in range(4)]
print(f"按旧权重读到第 {N:,} 个样本时，三份各用掉 {used1}")
print(f"换成新权重、consumed_samples 不变地重启：新索引认为已经用掉 {used2}")
for d, name in enumerate(["web", "edu", "synth"]):
    diff = used2[d] - used1[d]
    tag = "从未读过却被当成读过（跳过）" if diff > 0 else ("读过的会再读一遍" if diff < 0 else "不变")
    print(f"  {name:5s}：{used1[d]:>7,} → {used2[d]:>7,}，差 {diff:+,}（{tag}）")
print(f"  新来源 new：{used2[3]:,}，差 +{used2[3]:,}（前 {used2[3]:,} 个样本从未读过却被当成读过）")

# 按行（文档）定权重时，token 比例是多少：Energon 的 BinIdx、Ray Data 的 mix 都按样本数配比
tok = [w * a for w, a in zip(W1, AVG.values())]
print("每篇平均 token：" + "，".join(f"{k} {v:.0f}" for k, v in AVG.items()))
print("按篇数配 0.60 / 0.25 / 0.15 时，token 比例是 " + " / ".join(f"{t/sum(tok):.3f}" for t in tok))
