# per-step-selection

《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》和《算子开发（10）：采样算子——每步按请求选实现》的练习代码。只依赖 torch 和标准库，CPU 上就能跑（在 PyTorch 2.2.2 上运行过）。通信部分用张量列表模拟多个 rank，验证的是数值、分发逻辑和分块顺序，不涉及真实的跨卡通信，也不测时间。

| 脚本 | 文章 | 内容 | 预期输出在文章哪一节 |
|---|---|---|---|
| `allreduce_dispatch.py` | 通信算子 | 行并行线性层的部分和、朴素 all-reduce、两个带 `should_use` 的实现、按消息大小选实现的分发器 | 第三章第 1 节、第 3 节；两段「附加」文章没有贴 |
| `rs_ag_overlap.py` | 通信算子 | reduce-scatter + all-gather = all-reduce；分块 GEMM + 逐块发送的 reduce-scatter 与 all-gather | 第九章第 2 节、第 4 节 |
| `sampling.py` | 采样算子 | top-k / top-p 过滤、softmax 后抽样与 Gumbel-max、每请求一个 generator、由 (seed, pos, token) 算噪声 | 第三章第 1–4 节；「附加」一段对应第二章第 3 节的手算表 |
| `logits_pipeline.py` | 采样算子 | 结构化输出的 bitmask、logit bias、惩罚、温度、min-p、top-k / top-p 的顺序 | 第六章第 2、3 节 |
| `spec_decode_rejection.py` | 采样算子 | 投机解码的拒绝采样：一个请求的逐位置验证，50 万次试验的输出分布 | 第七章第 2 节 |

运行：

```bash
python allreduce_dispatch.py   # T = 8192 那一次要几百 MB 内存
python rs_ag_overlap.py
python sampling.py
python logits_pipeline.py
python spec_decode_rejection.py
```

脚本都固定了随机种子（`logits_pipeline.py` 没有随机数），重跑输出不变。
