# gpu-cluster-and-resources

博客系列[《集群与资源：把一组 GPU 节点变成可调度、可维修的资源池》](https://arganzheng.life/gpu-cluster-and-resources.html)的配套代码。

| 脚本 | 对应文章 | 做什么 | 依赖 |
|---|---|---|---|
| `spares.py` | [《集群可靠性》](https://arganzheng.life/cluster-reliability-gpu-node-lifecycle.html) | 由故障率和离开时间算要备几台节点；5 分钟内坏几台该触发熔断；开训前检查要花多少卡时 | 标准库 |
| `dra/` | [《DRA》](https://arganzheng.life/dra-gpus-slices-nics-and-nvlink-domains.html) | 在 kind 集群里用示例驱动走一遍 DRA：按显存选卡、第二选择、老写法、切卡、按容量分、GPU 与网卡成对。不需要 GPU | docker、kind、kubectl、helm、jq |
| `sched/` | [《AI 任务调度》](https://arganzheng.life/ai-job-scheduling-gang-queue-topology.html) | 在 kind 集群里比较原生调度器、原生 PodGroup、Kueue、Volcano：半启动、准入、借用、回收。GPU 数是假报的，训练用 CPU | docker、kind、kubectl、helm、jq |
| `rdma/` | [《RDMA 进容器》](https://arganzheng.life/rdma-networking-in-containers.html) | `run.sh` 用 Soft-RoCE 看容器里缺一样东西会怎样；`k8s/` 是真 RDMA 网卡集群用的清单，没有在真集群上跑过 | Linux、root、docker、rdma-core |
| `storage/` | [《存储与 checkpoint I/O》](https://arganzheng.life/storage-and-checkpoint-io.html) | `stripe.py` 算条带怎样摊到 OST；`dcp-bench.py` 量 DCP 写 checkpoint 的几种写法 | 标准库；`dcp-bench.py` 要 PyTorch 2.16 |

```bash
python spares.py                                          # 复现文中的数字，输出见 expected/spares.txt
python spares.py --nodes 256 --rate 2.34 --swap-hours 48  # 换成自己集群的节点数、故障率、换件时间
```

故障率取自公开论文，离开时间是文中写明的假设。结果是推算，不是实测；算自己的集群时，请换成自己的维修记录。

```bash
cd dra && ./run.sh    # 建集群、跑完各步、删集群，约 3 分钟；输出见 dra/expected/out.txt
```

`kindest/node` 没有发布 v1.38.0 的镜像，先自己构建：`kind build node-image --type release v1.38.0 --image kindest/node:v1.38.0`。输出由 GitHub Actions（`.github/workflows/dra-kind.yml`）跑出；GPU 和网卡是模拟的，调度器、kubelet 和 DRA 的 API 是真的。

`sched/run.sh` 用法相同，约 15 分钟，输出见 `sched/expected/out.txt`；`rdma/` 和 `storage/` 的输出也由各自的 workflow 跑出，见各目录的 `expected/`。GitHub 机器的磁盘和网络不代表真集群，里面的耗时只用来比较写法。

其他各篇的 YAML 配置写在文章里，要在有 GPU 节点的 Kubernetes 集群上运行，没有收录在这里。
