# gpu-cluster-and-resources

博客系列[《集群与资源：把一组 GPU 节点变成可调度、可维修的资源池》](https://arganzheng.life/gpu-cluster-and-resources.html)的配套代码。

| 脚本 | 对应文章 | 做什么 | 依赖 |
|---|---|---|---|
| `spares.py` | [《集群可靠性》](https://arganzheng.life/cluster-reliability-gpu-node-lifecycle.html) | 由故障率和离开时间算要备几台节点；5 分钟内坏几台该触发熔断；开训前检查要花多少卡时 | 标准库 |

```bash
python spares.py                                          # 复现文中的数字，输出见 expected/spares.txt
python spares.py --nodes 256 --rate 2.34 --swap-hours 48  # 换成自己集群的节点数、故障率、换件时间
```

故障率取自公开论文，离开时间是文中写明的假设。结果是推算，不是实测；算自己的集群时，请换成自己的维修记录。

其他各篇的 YAML 配置写在文章里，要在有 GPU 节点的 Kubernetes 集群上运行，没有收录在这里。
