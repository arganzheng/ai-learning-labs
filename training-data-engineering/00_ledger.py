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
# 11 页/秒是整个作业一（抽取 + 规则）的速度，不再除抽取占比；20、100 只是抽取的速度
for v, whole in ((11, True), (20, False), (100, False)):
    j = PAGES / v / 3600 / (1 if whole else EXTRACT_SHARE)
    what = "整个作业一" if whole else "抽取    "
    print(f"  {what} {v:>3} 页/秒/核：作业一 {j:>8,.0f} 核·小时，{cpu_total} 核跑 {j/cpu_total:5.1f} 小时")
print(f"作业二每张卡要配 tokenize 核：{dps:.0f} ÷ {TOKENIZE_DPS} = {dps/TOKENIZE_DPS:.1f} 个；8 卡 {8*dps/TOKENIZE_DPS:.0f} 个（每台 GPU 节点 {H100_NODE_CORES} 核）")

print("\n== 第二篇：去重各步的数据量（NeMo Curator v1.4.0 默认参数）==")
N = dedup_docs
R = N - FW_DOCS                  # 去重删掉的篇数
print(f"去重输入 N ≈ {N/1e6:.0f}M 篇，删掉 R = N − {FW_DOCS/1e6:.0f}M ≈ {R/1e6:.0f}M 篇")
pq_per_doc = FW_PARQUET_B / FW_DOCS
print(f"读入 Parquet（按 FineWeb 每篇 {pq_per_doc:,.0f} B 推算）≈ {N*pq_per_doc/1e12:.2f} TB")
ex_row = 8 + 32 + 4              # int64 id + md5 十六进制字符串 32 B + 字符串偏移 4 B
print(f"精确去重：每行 {ex_row} B（id + md5），按哈希 shuffle {N*ex_row/1e9:.0f} GB")
sig = 20 * 13 * 4                # 20 band × 13 个 32 位哈希
print(f"MinHash 签名：{20*13} 个 × 4 B = {sig} B/篇，合计 {N*sig/1e9:.0f} GB（落盘）")
lsh_row = 8 + 36 + 4             # int64 id + "bNN_"+md5 约 36 B + 偏移 4 B
print(f"LSH 一行（id, bucket）≈ {lsh_row} B；每篇每个 band 一行")
print(f"  每轮 5 个 band：{N*5/1e9:.2f}B 行，{N*5*lsh_row/1e9:.0f} GB；4 轮合计 {N*20*lsh_row/1e9:.0f} GB")
for g, n in ((8, 1), (24, 3), (32, 4)):
    print(f"  {g:>2} 卡（{n} 台）：每轮离开本卡 {(g-1)/g:.0%} ≈ {N*5*lsh_row*(g-1)/g/1e9:.0f} GB，跨节点 {(n-1)/n:.0%} ≈ {N*5*lsh_row*(n-1)/n/1e9:.0f} GB")
print(f"边（两个 int64 = 16 B）：至少 R 条 = {R*16/1e9:.1f} GB；20 个 band 都撞上时最多约 20R = {20*R*16/1e9:.0f} GB（假设）")
dt_line = 8 * 8 + 4              # datatrove：每桶 8 个 64 位哈希 + 4 B 文档号
print(f"对照 datatrove（FineWeb 配置 14 桶 × 8 个 64 位）：每篇 {14*dt_line} B，合计 {N*14*dt_line/1e9:.0f} GB")
print("S 曲线 P = 1 − (1 − s^r)^b：")
for s_ in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
    p1 = 1 - (1 - s_**8)**14; p2 = 1 - (1 - s_**13)**20
    print(f"  s = {s_:.2f}：datatrove(r=8,b=14) {p1:6.1%}   Curator(r=13,b=20) {p2:6.1%}")
print(f"阈值近似 (1/b)^(1/r)：datatrove {(1/14)**(1/8):.3f}，Curator {(1/20)**(1/13):.3f}")
# 语义去重：在模糊去重之后的 FW_DOCS 篇上做；embeddinggemma-300m，768 维，float16 存
D, P_EMB, MFU, H100_FP16 = 768, 3.08e8, 0.30, 989e12   # MFU 30% 是假设
emb_b = FW_DOCS * D * 2
print(f"语义去重：{FW_DOCS/1e6:.0f}M 篇 × {D} 维 × 2 B = {emb_b/1e9:.0f} GB 向量")
flops = 2 * P_EMB * FW_TOK
print(f"  算向量：2 × {P_EMB:.3g} 参数 × {FW_TOK/1e9:.0f}B token = {flops:.2e} FLOP；MFU {MFU:.0%}（假设）→ {flops/(MFU*H100_FP16)/3600:.0f} H100 小时")
for K in (100, 1000):
    pw = D * FW_DOCS**2 / K
    print(f"  簇内两两：K = {K:>4} 个等大簇 → 每簇 {FW_DOCS/K/1e6:.2f}M 篇 {FW_DOCS/K*D*2/1e9:.1f} GB，约 {pw:.2e} FLOP（每对 {D} 次乘加），峰值算力下 {pw/H100_FP16/60:.1f} 分钟")

print("\n== c：合成数据 ==")
avg_out = FP_TOK / FP_SAMPLES
print(f"FinePhrase 每条输出平均 {avg_out:.0f} token；核对 {FP_GPU_H}×3600×{FP_TPS} = {FP_GPU_H*3600*FP_TPS/1e9:.0f}B")
syn_tok = EDU_DOCS * 4 * avg_out
syn_h = syn_tok / FP_TPS / 3600
print(f"{EDU_DOCS/1e6:.2f}M 篇 × 4 × {avg_out:.0f} = {syn_tok/1e9:.1f}B token")
print(f"÷ {FP_TPS} token/s/卡 = {syn_h:,.0f} H100 小时；32 卡 {syn_h/GPUS:.1f} 小时 = {syn_h/GPUS/24:.2f} 天")
print(f"FinePhrase 全量：100 卡 {FP_GPU_H/100/24:.1f} 天")

print("\n== 第三篇：一个引擎实例 ==")
# SmolLM2-1.7B-Instruct config.json：24 层，32 个 KV 头（没有 GQA），head_dim 64，bf16
LAYERS, KV_HEADS, HEAD_DIM, PARAMS = 24, 32, 64, 1.71e9
TPL = (111 + 137 + 116 + 89) / 4   # 四个模板套上聊天模板后、不含文档的 token 数（SmolLM2 tokenizer 实测）
edu_doc_tok = edu_tok / EDU_DOCS   # 按 GPT-2 token 计，假设 SmolLM2 tokenizer 的篇长相同
prompt = edu_doc_tok + TPL
print(f"每条请求的输入 ≈ {edu_doc_tok:.0f}（文档）+ {TPL:.0f}（模板）= {prompt:.0f} token，输出 {avg_out:.0f}")
p_tok = EDU_DOCS * 4 * prompt
print(f"prefill 合计 {p_tok/1e9:.1f}B token，是输出的 {p_tok/syn_tok:.1f} 倍")
share = EDU_DOCS * (edu_doc_tok + 4 * TPL)
print(f"文档放在模板前面、四种格式共享文档前缀：prefill {share/1e9:.1f}B token，少 {1-share/p_tok:.0%}")
pf = 2 * PARAMS * p_tok
print(f"prefill 算量 2 × {PARAMS:.3g} × {p_tok:.3g} = {pf:.2e} FLOP；按 50% 利用率（假设）{pf/(0.5*989e12)/3600:.0f} H100 小时")
kv = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2
print(f"KV cache 每 token {kv:,} B = {kv/1024:.0f} KiB")
pool = 80e9 * 0.90 - PARAMS * 2 - 4e9   # 4 GB 给激活与 CUDA graph（假设）
ctx = prompt + avg_out / 2
print(f"KV 池 ≈ 72 − {PARAMS*2/1e9:.1f}（权重）− 4（假设）= {pool/1e9:.1f} GB → {pool/kv/1e3:.0f}k token")
print(f"一条在跑的序列平均占 {prompt:.0f} + {avg_out/2:.0f} = {ctx:.0f} token → 同时约 {pool/kv/ctx:.0f} 条（max_num_seqs=2048 不是瓶颈）")
print(f"每个 decode 步要读：权重 {PARAMS*2/1e9:.1f} GB + 在跑序列的 KV ≈ {pool/1e9:.0f} GB")

