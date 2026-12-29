"""《训练数据工程》系列的总账：CC-MAIN-2024-10 每一段多少文档、多少核·小时、多少 GPU 小时。

公开数字与假设写在每个常数旁边；只用标准库。用法：python 00_ledger.py
"""
# ---- 公开数字 ----
PAGES = 3.16e9                  # CC-MAIN-2024-10 页面数（Common Crawl 公告）
WARC_FILES = 90_000
WARC_TIB = 90.36
FW_DOCS = 275_924_241           # FineWeb CC-MAIN-2024-10 行数（datasets-server）
FW_TOK = 212.6e9                # GPT-2 token（FineWeb 数据卡）
FW_PARQUET_B = 624_181_992_764
EDU_DOCS = 19_983_600
EDU_PARQUET_B = 61_337_371_523
# FineWeb 论文：96 快照合计 base filter 后 36T，逐快照 MinHash 后 20T（去重留下 20/36）。
# datatrove examples/fineweb.py：所有规则（含 C4、FineWeb 规则）都在去重之前，去重之后只做 PII。
# 假设：本快照去重留下的比例与 96 快照合计相同，且规则与去重的比例可交换。
R_DEDUP = 20 / 36
EDU_GPU_H_15T = 6000            # FineWeb-Edu 论文/数据卡：给 15T token 打分 6k H100 小时
FP_TOK, FP_SAMPLES, FP_GPU_H, FP_TPS = 486e9, 1.35e9, 14_700, 9200   # FinePhrase 表 10 / 第 6 节
H100_NODE_CORES = 112           # DGX H100：2 × 56 核 Xeon 8480C
GPUS = 32

# ---- 假设 ----
# trafilatura 每核每秒页数。依据：FineWeb 的 examples/fineweb.py 给一个快照开 8000 个单核任务、
# 每个限时 10 小时，跑得完就说明不低于 3.16e9 / (8000 × 36000) ≈ 11；01_stage_throughput.py
# 在 2013 年的 i7-4770HQ 上单核测得约 8。服务器核按 20 算。
EXTRACT_PPS = 20
EXTRACT_SHARE = 0.79           # 01_stage_throughput.py：抽取占作业一各段 CPU 时间的比例
TOKENIZE_DPS = 203              # 02_score_batches.py：BERT tokenizer 单核每秒篇数（i7-4770HQ）
CPU_NODES, CPU_NODE_CORES = 16, 128   # 设定：16 台 128 核 CPU 节点

print("== 语料 ==")
print(f"每个 WARC 文件约 {PAGES/WARC_FILES:,.0f} 页、{WARC_TIB*1024/WARC_FILES:.2f} GiB")
print(f"FineWeb 每篇平均 {FW_TOK/FW_DOCS:.0f} GPT-2 token")
edu_tok = EDU_PARQUET_B / (FW_PARQUET_B / FW_TOK)
print(f"Edu 子集 token（按 Parquet 字节比推算）≈ {edu_tok/1e9:.1f}B，每篇约 {edu_tok/EDU_DOCS:.0f}")

print("\n== b：各级 token（按 FineWeb 全量比例推算到本快照）==")
dedup_in = FW_TOK / R_DEDUP
dedup_docs = dedup_in/(FW_TOK/FW_DOCS)
print(f"全部规则之后（去重输入）≈ {dedup_in/1e9:.0f}B token ≈ {dedup_docs/1e6:.0f}M 篇（按每篇 {FW_TOK/FW_DOCS:.0f} token）")
print(f"最终 {FW_TOK/1e9:.1f}B token，{FW_DOCS/1e6:.1f}M 篇")

print("\n== a：各段的核·小时与 GPU 小时 ==")
ext_ch = PAGES / EXTRACT_PPS / 3600
print(f"抽取：{PAGES:.3g} 页 ÷ {EXTRACT_PPS} 页/秒/核 = {ext_ch:,.0f} 核·小时")
job1_ch = ext_ch / EXTRACT_SHARE
print(f"作业一合计（抽取占 {EXTRACT_SHARE:.0%}）：{job1_ch:,.0f} 核·小时")
gpu_per_tok = EDU_GPU_H_15T / 15e12
score_after = FW_TOK * gpu_per_tok
score_before = dedup_in * gpu_per_tok
print(f"打分（去重之后，{FW_TOK/1e9:.1f}B token）：{score_after:.0f} H100 小时；32 卡 {score_after/GPUS:.1f} 小时")
print(f"打分（去重之前，{dedup_in/1e9:.0f}B token）：{score_before:.0f} H100 小时（{score_before/score_after:.1f} 倍）")
dps = FW_DOCS / (score_after * 3600)
print(f"每卡每秒约 {dps:.0f} 篇；每卡每秒 {FW_TOK/(score_after*3600):,.0f} GPT-2 token")
print(f"单位吞吐比：每卡 {dps:.0f} 篇/秒 ÷ 每核 {EXTRACT_PPS} 页/秒 = {dps/EXTRACT_PPS:.0f} 倍")
print(f"处理量比：{PAGES/1e9:.2f}B 页 ÷ {FW_DOCS/1e6:.0f}M 篇 = {PAGES/FW_DOCS:.1f} 倍")
need = PAGES / dedup_docs * dps / EXTRACT_PPS
print(f"若抽取与打分放进一个作业（打分在去重前）：每张卡要 {PAGES/dedup_docs:.2f} 页/篇 × {dps:.0f} ÷ {EXTRACT_PPS} = {need:.0f} 个核；32 卡要 {need*GPUS:,.0f} 核 = {need*GPUS/H100_NODE_CORES:.1f} 台 GPU 节点的 CPU")
cores4 = 4 * H100_NODE_CORES
print(f"只用 4 台 GPU 节点自带的 {cores4} 核：抽取 {ext_ch/cores4:.1f} 小时；同期打分只需 {score_before/(ext_ch/cores4):.1f} 张卡，GPU 空闲 {1-score_before/(ext_ch/cores4)/GPUS:.0%}")
print(f"FineWeb 配置的预算上限：8000 任务 × 10 小时 = 80,000 核·小时 → 每核每秒至少 {PAGES/(8000*36000):.1f} 页")
cpu_total = CPU_NODES * CPU_NODE_CORES + cores4
print(f"作业一用 {CPU_NODES} 台 × {CPU_NODE_CORES} 核 + GPU 节点 {cores4} 核 = {cpu_total} 核：{job1_ch/cpu_total:.1f} 小时")
for v in (11, 20, 100):
    j = PAGES / v / 3600 / EXTRACT_SHARE
    print(f"  抽取速度 {v:>3} 页/秒/核：作业一 {j:>8,.0f} 核·小时，{cpu_total} 核跑 {j/cpu_total:5.1f} 小时")
print(f"作业二每张卡要配 tokenize 核：{dps:.0f} ÷ {TOKENIZE_DPS} = {dps/TOKENIZE_DPS:.1f} 个；8 卡 {8*dps/TOKENIZE_DPS:.0f} 个（每台 GPU 节点 {H100_NODE_CORES} 核）")

print("\n== c：合成数据 ==")
avg_out = FP_TOK / FP_SAMPLES
print(f"FinePhrase 每条输出平均 {avg_out:.0f} token；核对 {FP_GPU_H}×3600×{FP_TPS} = {FP_GPU_H*3600*FP_TPS/1e9:.0f}B")
syn_tok = EDU_DOCS * 4 * avg_out
syn_h = syn_tok / FP_TPS / 3600
print(f"{EDU_DOCS/1e6:.2f}M 篇 × 4 × {avg_out:.0f} = {syn_tok/1e9:.1f}B token")
print(f"÷ {FP_TPS} token/s/卡 = {syn_h:,.0f} H100 小时；32 卡 {syn_h/GPUS:.1f} 小时 = {syn_h/GPUS/24:.2f} 天")
print(f"FinePhrase 全量：100 卡 {FP_GPU_H/100/24:.1f} 天")
