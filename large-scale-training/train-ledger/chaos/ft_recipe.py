# train-ledger/chaos/ft_recipe.py：在 torchtitan 0.5.0 自带的 recipe 上改三个字段
from torchtitan_recipes.torchft.llama3 import llama3_torchft_replica_0, llama3_torchft_replica_1

def _per_step(config):
    config.fault_tolerance.semi_sync_method = None          # 每步 quorum、每步副本间 all-reduce
    config.fault_tolerance.process_group_timeout_ms = 60000 # 副本间先超时
    config.comm.train_timeout_seconds = 120                 # 副本内的 watchdog 后超时
    return config

def replica_0(): return _per_step(llama3_torchft_replica_0())
def replica_1(): return _per_step(llama3_torchft_replica_1())
