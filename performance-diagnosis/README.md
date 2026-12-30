# performance-diagnosis

博客系列[《全栈性能诊断：从现象追到根因》](https://arganzheng.life/full-stack-performance-diagnosis.html)的配套代码。

| 脚本 | 对应文章 | 做什么 | 要什么 |
|---|---|---|---|
| `step_timer.py` | [《诊断方法》](https://arganzheng.life/performance-diagnosis-bounds-and-elimination.html) | 给训练的一步分段计时，单列剩余 | PyTorch，CPU 即可 |
| `gpu_matmul.py` | 同上 | 每张卡单独跑同一个矩阵乘，互相比 | NVIDIA GPU |
| `compare_ranks.py` | [《训练变慢》](https://arganzheng.life/slow-training-from-step-time-to-root-cause.html) | 比较各 rank 的取数据和前向时间，指出最慢的 | PyTorch，CPU 即可 |
| `grab_trace.py` | 同上 | 训练不停，从外面抓某几个 rank 的时间线 | PyTorch 2.16.0、jinja2、aiohttp，CPU 即可 |
| `cpu_quota_stall.py`、`run_cpu_quota.sh` | [《推理变慢》](https://arganzheng.life/slow-inference-from-ttft-and-tpot-to-root-cause.html) | 复现容器 CPU 配额用完后引擎循环停住 | Linux、cgroup v2、Docker，最好 16 核以上 |
| `ab.py` | 同上 | 两组请求只差 schema 是否相同 | 一个 vLLM 服务 |
| `collect.sh` | [《卡住与偶发抖动》](https://arganzheng.life/hangs-and-intermittent-stalls.html) | 在每台机器上收集卡住的现场 | Linux、py-spy、NVIDIA GPU |
| `make_fr_records.py`、`first_stopped.py` | 同上 | 构造 8 份通信记录；找最先停下的 rank | Python 标准库 |
| `ringwatch.py` | 同上 | 慢步触发，保存最近 30 s 的记录 | Linux、cgroup v2、PyTorch，CPU 即可 |
| `compare.py` | [《性能回归》](https://arganzheng.life/performance-regressions-bisection-and-prevention.html) | 两组吞吐：退化、没有退化，还是分不出来 | Python 标准库 |
| `ab.sh`、`bisect_vllm.sh`、`nightly_check.sh`、`record.sh` | 同上 | 交替测两个镜像；二分提交；每晚检查；存环境 | Docker、vLLM、jq、NVIDIA GPU |

不要 GPU 的几个可以直接试：

```bash
python step_timer.py
torchrun --nproc-per-node 4 compare_ranks.py                          # rank 2 故意慢 25%
torchrun --nproc-per-node 4 ringwatch.py /tmp/ring                    # rank 1 在第 70 步变慢，4 个 rank 都存盘（Linux）
torchrun --nproc-per-node 2 grab_trace.py                             # 得到 rank0.json、rank1.json
python make_fr_records.py /tmp/fr && python first_stopped.py /tmp/fr rank_
python compare.py 3067,3178,3131 2402,2433,2424                       # 门槛默认 10%，第三个参数可以改
```

上面这些在 CI 里每次都跑。要 GPU 或 vLLM 的脚本只做语法检查，或者用假的命令走过流程，各自验证到哪一步写在文章开头的表里。

## CPU 配额复现

```bash
./run_cpu_quota.sh | tee expected/cpu_quota.txt    # 配额 2 核、6 核、不限配额三组，约 12 分钟
```

「引擎」和「编译」都是模拟的进程，配额和限流由真实的内核执行。编译进程的数目要小于机器核数，放不下的会自动跳过。

## 实测结果

8 核虚拟机（内核 6.8.0，cgroup v2，Docker 29.10.0），跑了两遍，完整输出在 `expected/cpu_quota.txt` 和 `expected/cpu_quota-2.txt`（第一份删掉了拉镜像的日志）。引擎一步平时约 8 ms，下表是每一步间隔的 P99，单位 ms，两个数是两遍的结果：

| 编译进程 | 配额 2 核 | 配额 6 核 | 不限配额 | 配额 2 核时推算每 100 ms 停多久 |
|---:|---:|---:|---:|---:|
| 0 | 9.8 / 10.3 | 8.8 / 9.6 | 9.5 / 8.9 | 0 |
| 2 | 16.3 / 11.1 | 8.7 / 9.2 | 8.4 / 9.6 | 0 |
| 3 | 43.4 / 43.7 | 8.5 / 9.1 | 9.4 / 8.6 | 33.3 |
| 4 | 59.8 / 59.9 | 8.7 / 8.4 | 8.4 / 9.3 | 50.0 |
| 6 | 77.8 / 76.0 | 11.3 / 11.0 | 8.3 / 9.8 | 66.7 |

- 同样 6 个编译进程，不限配额时 P99 没有变化，所以变慢来自配额，不是抢核。
- P99 约等于一步的 8 ms 加上推算停的时间；P50 在所有组里都是 8.1 ms，只看 P50 发现不了。
- 限流周期的比例不能说明停了多久：配额 2 核、2 个进程和 6 个进程都是 100%，P99 却差好几倍。要看停住的时间（`cpu.stat` 的 `throttled_usec`）或间隔的 P99。
- 这台机器只有 8 核，8 个及以上的进程没有测。
