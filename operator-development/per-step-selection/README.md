# per-step-selection

《算子开发（06）：每步动态选择的算子——all-reduce 与采样》的练习代码。只依赖 torch 和标准库，CPU 上就能跑（在 PyTorch 2.2.2 上运行过）。all-reduce 部分用张量列表模拟多个 rank，验证的是数值和分发逻辑，不涉及真实的跨卡通信。

| 脚本 | 内容 | 预期输出在文章哪一节 |
|---|---|---|
| `allreduce_dispatch.py` | 行并行线性层的部分和、朴素 all-reduce、两个带 `should_use` 的实现、按消息大小选实现的分发器 | 第三章第 1 节、第 3 节；两段「附加」文章没有贴 |
| `sampling.py` | top-k / top-p 过滤、softmax 后抽样与 Gumbel-max、每请求一个 generator、由 (seed, pos, token) 算噪声 | 第九章第 1–4 节；「附加」一段对应第八章第 3 节的手算表 |

运行：

```bash
python allreduce_dispatch.py   # T = 8192 那一次要几百 MB 内存
python sampling.py
```

两个脚本都固定了随机种子，重跑输出不变。
