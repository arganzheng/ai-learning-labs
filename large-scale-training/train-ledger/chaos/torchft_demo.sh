# train-ledger/chaos/torchft_demo.sh — 8 卡：两个副本组，各 4 卡（HSDP，副本内 FSDP=4），任一组可被杀掉再拉起
# 在 torchtitan 0.5.0 仓库根目录执行；PYTHONPATH 让 ft_recipe 能被导入
export PYTHONPATH=$TRAIN_LEDGER/chaos:$PYTHONPATH TORCHFT_LIGHTHOUSE=http://localhost:29510
# shell 0：Lighthouse（min_replicas=1：剩一个组也继续；join_timeout 10 s：掉线后最多等 10 s 成立新 quorum）
RUST_BACKTRACE=1 torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
# shell 1 / shell 2：两个 torchtitan 实例，副本号写在 recipe 里
NGPU=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MODULE=ft_recipe CONFIG=replica_0 ./run_train.sh
NGPU=4 CUDA_VISIBLE_DEVICES=4,5,6,7 MODULE=ft_recipe CONFIG=replica_1 ./run_train.sh
# 演练：Ctrl-C 杀掉 shell 2；等 shell 1 的日志显示新 quorum 后再重新执行 shell 2 的命令
