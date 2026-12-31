# runtime-and-selection

一次算子调用到底选到了哪个实现、选不到时怎么办。照 vLLM v0.35.0 的规则写的最小版本，不 import vLLM，不需要 GPU。

对应文章：

- [《多实现的选择与回退》](https://arganzheng.life/multiple-implementations-selection-and-fallback.html)：`selection_layer.py`、`layer_backends.py`；
- [《算子的运行与排障》](https://arganzheng.life/operator-runtime-and-troubleshooting.html)：`runtime_steps.py`、`eager_norm_case.py`、`layer_backends.py`。

| 脚本 | 内容 | 输出在文章哪里 |
|---|---|---|
| `selection_layer.py` | 一个最小的选择层：有序候选、能力检查、留下理由、兜底、每次调用只计数；两种权重布局能不能互读；解量化兜底的读写量 | 《多实现的选择与回退》第二、三、五、六章 |
| `layer_backends.py` | 用 vLLM 自己的格式函数，打印启动时那张「各层选中了谁」的汇总表 | 《多实现的选择与回退》第四章，《算子的运行与排障》第八章 |
| `runtime_steps.py` | 候选表怎样合并、过滤、截断；三次 RMSNorm 调用各选到谁；编译缓存目录名；CUDA Graph 补齐到档位；两种实现的输出差多少；profiler 里的 8 个原语 | 《算子的运行与排障》第二、三、四、七、八、九章的图 |
| `eager_norm_case.py` | 一个案例：`weight` 是 fp32，手写 kernel 接不了，每步从 65 个 kernel 变成 712 个 | 《算子的运行与排障》第九章第 5 节 |

```bash
python selection_layer.py
python layer_backends.py <vLLM v0.35.0 源码目录>
python runtime_steps.py
python eager_norm_case.py
```

只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），`layer_backends.py` 另要一份 vLLM 源码。`vllm_c`、`Machete` 这些名字在这里只是候选的名字，不启动对应的 CUDA kernel。
