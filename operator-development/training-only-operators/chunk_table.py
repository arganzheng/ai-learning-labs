"""融合优化器怎样把多个张量装进几次 kernel 启动：切块、查表。

运行：python chunk_table.py       # 只用标准库
对应文章：《算子开发（12）：融合优化器》第四章第 2 节。
"""


def build_launches(numels, chunk, max_blocks):
    """返回每次启动的表，一行是（第几个张量，第几块）；线程块号就是行号。"""
    table = [(t, c) for t, n in enumerate(numels) for c in range((n + chunk - 1) // chunk)]
    return [table[i:i + max_blocks] for i in range(0, len(table), max_blocks)]


def blocks_of(launch, numels, chunk):
    """每个线程块按表算出自己负责的一段：起点和个数。"""
    return [(t, c * chunk, min(chunk, numels[t] - c * chunk)) for t, c in launch]


if __name__ == "__main__":
    numels = [5, 10, 3]
    for k, launch in enumerate(build_launches(numels, chunk=4, max_blocks=4), start=1):
        print(f"第 {k} 次启动")
        for block, (t, start, count) in enumerate(blocks_of(launch, numels, 4)):
            print(f"  线程块 {block}：张量 {t}，从第 {start} 个起 {count} 个数")
