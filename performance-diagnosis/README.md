# performance-diagnosis

博客系列[《全栈性能诊断：从现象追到根因》](https://arganzheng.life/full-stack-performance-diagnosis.html)的配套代码。

| 脚本 | 对应文章 | 做什么 | 依赖 |
|---|---|---|---|
| `cpu_quota_stall.py`、`run_cpu_quota.sh` | [《推理变慢》](https://arganzheng.life/slow-inference-from-ttft-and-tpot-to-root-cause.html) | 复现容器 CPU 配额用完后引擎循环停住：同样的引擎，逐步增加占 CPU 的进程，量每一步的间隔和限流次数。不需要 GPU | Linux、cgroup v2、docker，最好 16 核以上 |

```bash
./run_cpu_quota.sh | tee expected/cpu_quota.txt    # 配额 2 核、6 核、不限配额三组，约 12 分钟
```

「引擎」和「编译」都是模拟的进程，配额和限流由真实的内核执行。编译进程的数目要小于机器核数，放不下的会自动跳过。
