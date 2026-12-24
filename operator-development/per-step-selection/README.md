# per-step-selection

《算子开发（09）：通信算子——all-reduce 及其与计算的重叠》和《算子开发（10）：采样算子——每步按请求选实现》的练习代码。除 `triton_all_reduce.py` 要装 Triton 外，只依赖 torch 和标准库，CPU 上就能跑（在 PyTorch 2.2.2 上运行过）。`shm_all_reduce.py` 用两个进程加共享内存真的互相读数据；`rs_ag_overlap.py` 用列表模拟多张卡。验证的都是数值和先后顺序，没有在多张 GPU 上跑过，也不说明快慢。

| 脚本 | 文章 | 内容 | 预期输出在文章哪一节 |
|---|---|---|---|
| `shm_all_reduce.py` | 通信算子 | 两个进程加一块共享内存的 all-reduce：一阶段、两阶段、去掉一次等待会读到什么；按消息大小选实现，兜底用 gloo | 第二、三、五章；「附加」文章没有贴 |
| `triton_all_reduce.py` | 通信算子 | 「读两张卡的数据并相加」的 Triton kernel。没有 GPU 时加 `TRITON_INTERPRET=1` | 第三章 |
| `rs_ag_overlap.py` | 通信算子 | reduce-scatter + all-gather = all-reduce；算完一块发一块、来一段乘一段的顺序 | 第八、九章 |
| `sampling.py` | 采样算子 | top-k / top-p 过滤、softmax 后抽样与 Gumbel-max、每请求一个 generator、由 (seed, pos, token) 算噪声 | 第三章第 1–4 节；「附加」一段对应第二章第 3 节的手算表 |
| `logits_pipeline.py` | 采样算子 | 结构化输出的 bitmask、logit bias、惩罚、温度、min-p、top-k / top-p 的顺序 | 第六章第 2、3 节 |
| `spec_decode_rejection.py` | 采样算子 | 投机解码的拒绝采样：一个请求的逐位置验证，50 万次试验的输出分布 | 第七章第 2 节 |

运行：

```bash
python shm_all_reduce.py   # T = 8192 那一次要几百 MB 内存
TRITON_INTERPRET=1 python triton_all_reduce.py   # 没有 GPU 时
python rs_ag_overlap.py
python sampling.py
python logits_pipeline.py
python spec_decode_rejection.py
```

脚本都固定了随机种子（`logits_pipeline.py` 没有随机数），重跑输出不变。
