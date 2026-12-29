"""《CPU 与 GPU 混合的数据流水线》：打分段的 batch 与按长度排序。

输入是 01_stage_throughput.py 写出的 survivors.jsonl。用 FineWeb-Edu 分类器
（HuggingFaceFW/fineweb-edu-classifier，BERT 结构，最长 512 token）在 CPU 单线程上：
1. 计时 tokenize（CPU 段的活）；
2. 比较按原顺序和按长度排序组 batch 时，模型实际要算多少个 token（含 padding）；
3. 打分，统计 int_score 分布。
用法：python 02_score_batches.py survivors.jsonl
依赖：torch、transformers<4.50
"""
import json
import sys
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "HuggingFaceFW/fineweb-edu-classifier"
BATCH = 16


def padded_tokens(lengths, batch):
    """每个 batch 补齐到本 batch 最长的那条，返回模型实际算的 token 数。"""
    total = 0
    for i in range(0, len(lengths), batch):
        chunk = lengths[i:i + batch]
        total += max(chunk) * len(chunk)
    return total


def main(path):
    torch.set_num_threads(1)
    texts = [json.loads(line)["text"] for line in open(path)]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()

    t = time.perf_counter()
    enc = [tok(x, truncation=True, max_length=512)["input_ids"] for x in texts]
    dt = time.perf_counter() - t
    lengths = [len(e) for e in enc]
    print(f"{len(texts)} 篇，tokenize {dt:.2f} s，{len(texts) / dt:.0f} 篇/秒/核")
    print(f"长度（BERT token，截断到 512）：最短 {min(lengths)}，最长 {max(lengths)}，"
          f"截断的 {sum(n == 512 for n in lengths)} 篇")

    w = lengths[2:10]
    print(f"第 3–10 篇的长度：{w}；batch=4 原顺序要算 {padded_tokens(w, 4)}，"
          f"排序后要算 {padded_tokens(sorted(w), 4)}，真实 {sum(w)}")
    real = sum(lengths)
    unsorted = padded_tokens(lengths, BATCH)
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    srt = padded_tokens([lengths[i] for i in order], BATCH)
    print(f"batch={BATCH}：真实 token {real}；原顺序要算 {unsorted}（padding 占 {1 - real / unsorted:.0%}）；"
          f"按长度排序后要算 {srt}（padding 占 {1 - real / srt:.0%}）")

    scores = [0.0] * len(texts)
    t = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            batch = tok([texts[j] for j in idx], truncation=True, max_length=512,
                        padding="longest", return_tensors="pt")
            logits = model(**batch).logits.squeeze(-1)
            for j, s in zip(idx, logits.tolist()):
                scores[j] = s
    dt = time.perf_counter() - t
    print(f"打分 {dt:.1f} s，{len(texts) / dt:.1f} 篇/秒（CPU 单线程）")

    ints = [int(round(max(0, min(s, 5)))) for s in scores]
    hist = {k: ints.count(k) for k in range(6)}
    print("int_score 分布：", hist, f"；≥3 的 {sum(v for k, v in hist.items() if k >= 3)} 篇")
    best = max(range(len(texts)), key=lambda i: scores[i])
    print(f"最高分 {scores[best]:.2f}：{texts[best][:80]!r}")


if __name__ == "__main__":
    main(sys.argv[1])
