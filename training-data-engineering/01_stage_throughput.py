"""《CPU 与 GPU 混合的数据流水线》：作业一各段的单核吞吐。

读 CC-MAIN-2024-10 第一个 WARC 文件的前 16 MB（HTTP Range 下载），用 datatrove v0.11.0
里 FineWeb 用的同一组块（examples/fineweb.py 的顺序，URLFilter 除外）逐段处理，
单进程计时，所以每段的「篇/秒」就是一个核的吞吐。留下的文档写到 survivors.jsonl，
给 02_score_batches.py 用。

用法：
  curl -s -r 0-15999999 -o part.warc.gz \
    https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/segments/1707947473347.0/warc/CC-MAIN-20240220211055-20240221001055-00000.warc.gz
  python 01_stage_throughput.py part.warc.gz survivors.jsonl
依赖：datatrove[processing]==0.11.0（含 trafilatura、fasttext）
"""
import json
import sys
import time
import types

try:  # process_record 无条件 import magic；CC 的 WARC 都带 WARC-Identified-Payload-Type，用不到它
    import magic  # noqa: F401
except ImportError:
    def _no_magic(*a, **k):
        raise RuntimeError("记录缺 WARC-Identified-Payload-Type，需要装 libmagic")
    sys.modules["magic"] = types.SimpleNamespace(from_buffer=_no_magic)

from warcio.archiveiterator import ArchiveIterator

from datatrove.data import Document
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
)
from datatrove.pipeline.readers.warc import process_record


def read_warc(path):
    docs, records = [], 0
    with open(path, "rb") as f:
        try:
            for rec in ArchiveIterator(f):
                records += 1
                d = process_record(rec)
                if d is not None:
                    docs.append(Document(text=d["text"], id=d["id"], metadata={"url": d["url"]}))
        except (EOFError, OSError) as e:  # 文件在 16 MB 处被截断，最后一条记录读不完
            print(f"(读到截断处停止：{type(e).__name__})")
    return records, docs


def main(warc_path, out_path):
    t = time.perf_counter()
    records, docs = read_warc(warc_path)
    t_read = time.perf_counter() - t
    print(f"WARC 记录 {records} 条，其中 HTML 响应 {len(docs)} 页，读取+解码 {t_read:.2f} s")

    extractor = Trafilatura(favour_precision=True, timeout=1)
    stages = [
        ("语言识别 LanguageFilter", LanguageFilter()),
        ("GopherRepetitionFilter", GopherRepetitionFilter()),
        ("GopherQualityFilter", GopherQualityFilter()),
        ("C4QualityFilter", C4QualityFilter(filter_no_terminal_punct=False)),
        ("FineWebQualityFilter", FineWebQualityFilter()),
    ]
    # 预热：fastText 模型加载、nltk 分词器加载不算进吞吐
    warm = Document(text="This is a warm up sentence. It has words.", id="w")
    for _, f in stages:
        f.filter(warm)

    rows = []
    t = time.perf_counter()
    kept = []
    for d in docs:
        text = extractor.extract(d.text)
        if text:
            d.text = text
            kept.append(d)
    dt = time.perf_counter() - t
    rows.append(("正文抽取 Trafilatura", len(docs), len(kept), dt))
    docs = kept

    for name, f in stages:
        t = time.perf_counter()
        kept = []
        for d in docs:
            r = f.filter(d)
            ok = r[0] if isinstance(r, tuple) else r
            if ok:
                kept.append(d)
        rows.append((name, len(docs), len(kept), time.perf_counter() - t))
        docs = kept

    print(f"\n{'段':<26}{'输入':>6}{'留下':>6}{'耗时 s':>9}{'篇/秒/核':>10}")
    for name, n_in, n_out, dt in rows:
        print(f"{name:<26}{n_in:>6}{n_out:>6}{dt:>9.2f}{n_in / dt:>10.0f}")
    total = sum(r[3] for r in rows)
    print(f"{'合计（每个 HTML 页）':<26}{rows[0][1]:>6}{docs.__len__():>6}{total:>9.2f}{rows[0][1] / total:>10.0f}")
    print(f"抽取占 CPU 时间 {rows[0][3] / total:.0%}")

    with open(out_path, "w") as fo:
        for d in docs:
            fo.write(json.dumps({"id": d.id, "url": d.metadata["url"], "text": d.text}) + "\n")
    print(f"写出 {len(docs)} 篇到 {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
