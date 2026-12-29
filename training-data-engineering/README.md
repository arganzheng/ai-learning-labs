# training-data-engineering

博客系列《训练数据工程：从一份网页快照到训练读到的样本》的配套代码。全部只用 CPU。

| 脚本 | 对应文章 | 做什么 | 依赖 |
|---|---|---|---|
| `00_ledger.py` | 全系列 | CC-MAIN-2024-10 每一段的文档数、核·小时、GPU 小时（公开数字 + 写明的假设） | 标准库 |
| `01_stage_throughput.py` | 《CPU 与 GPU 混合的数据流水线》 | 读一个 WARC 文件的前 16 MB，用 datatrove v0.11.0 的 FineWeb 各段单进程计时 | `datatrove[processing]==0.11.0`、`spacy`、`faust-cchardet` |
| `02_score_batches.py` | 《CPU 与 GPU 混合的数据流水线》 | FineWeb-Edu 分类器：tokenize 吞吐、按长度排序前后的 padding、打分 | `torch`、`transformers<4.50` |
| `04_delivery.py` | 《交付给训练》 | GPT-2 tokenizer 单核吞吐；分片与读取的账（含 `bin_chunk_nbytes` 与 `.idx` 大小）；DP 64 → 56 时 Megatron 的整数位置怎样重新分；改混合权重后旧位置指向哪里 | 第 1 段要 `transformers`（与 02 同一个环境），其余标准库 |

`01` 与 `02` 的依赖有冲突（datatrove 0.11.0 要 `huggingface-hub>=2`，transformers 4.49 要 `<1.0`），要装在两个虚拟环境里。
输出在 `expected/`；计时数字与机器有关（`expected/` 里的是 Intel i7-4770HQ，单进程，机器上有其他负载）。

```bash
curl -s -r 0-15999999 -o part.warc.gz \
  https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/segments/1707947473347.0/warc/CC-MAIN-20240220211055-20240221001055-00000.warc.gz
python 01_stage_throughput.py part.warc.gz survivors.jsonl
python 02_score_batches.py survivors.jsonl
python 04_delivery.py survivors.jsonl
python 00_ledger.py
```
