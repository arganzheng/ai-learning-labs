# operator-engineering

《算子工程》系列的配套脚本，都在 CPU 上跑，不需要 GPU。

| 目录 | 内容 | 对应文章 |
|---|---|---|
| `performance-gate/` | `perf_gate.py`：最小的性能门禁，按机型存基线，阈值由重复运行的波动定，慢出阈值时以非零状态退出；只用标准库<br/>`demo.sh`：用示意数据走一遍录基线、退化、通过、变快、缺基线五种情形 | [《调优配置与性能回归》](https://arganzheng.life/tuning-configs-and-performance-regression.html)第七章第 4 节 |
| `ideal-selection-layer/` | `one_point_refactor.py`：把低比特线性层的候选表按「查得到理由、能排顺序、插件写明位置、登记了就比对」改一遍，改造前后各跑一次。四个候选用同一段参考代码代替，只说明协议走得通，不代表真实 kernel 的精度和耗时 | [《一个理想的算子选择层》](https://arganzheng.life/an-ideal-operator-selection-layer.html)第九章 |

## 运行

```bash
bash performance-gate/demo.sh
python ideal-selection-layer/one_point_refactor.py   # 要 PyTorch，在 2.2.2 上跑过
```
