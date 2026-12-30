# train-ledger/sweep/recipes.py -- torchtitan v0.5.0; MODULE=sweep.recipes CONFIG=<name> ./run_train.sh
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import AsyncTensorParallelTransform, apply_transforms
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.models.llama3 import llama3_8b, llama3_8b_activation_offload

NGPU, SEQ_LEN = 8, 8192
REMAT = {"none": lambda: None, "default": DefaultActivationRematConfig, "full": FullActivationRematConfig}


def _tune(cfg: Trainer.Config, *, graph: bool, batch: int = 1, steps: int = 60) -> Trainer.Config:
    tokens = batch * SEQ_LEN                                    # tokens per microbatch per DP rank
    cfg.training.num_tokens_per_microbatch_per_dp_rank = tokens
    cfg.dataloader.max_num_documents = c4_document_capacity(tokens)
    cfg.training.steps = steps
    cfg.training.disable_accelerator_graphs = not graph
    cfg.profiler = Profiler.Config(trace=KinetoTraceProfiler.Config(freq=50, warmup=3, active=1))
    return cfg


def _base(tp: int, remat: str, graph: bool, **kw) -> Trainer.Config:
    cfg = llama3_8b(SEQ_LEN)
    cfg.parallelism = ParallelismConfig(tensor_parallel_degree=tp, data_parallel_shard_degree=NGPU // tp)
    cfg.model = build_model_config("8B", seq_len=SEQ_LEN, parallelism=cfg.parallelism)
    cfg.activation_remat = REMAT[remat]()
    return _tune(cfg, graph=graph, **kw)


# The matrix: function name = config name, picked with CONFIG=...
def tp1_none_eager():     return _base(1, "none", False)
def tp1_none_graph():     return _base(1, "none", True)
def tp1_default_eager():  return _base(1, "default", False)
def tp1_default_graph():  return _base(1, "default", True)
def tp1_full_eager():     return _base(1, "full", False)
def tp1_full_graph():     return _base(1, "full", True)
def tp2_none_eager():     return _base(2, "none", False)
def tp2_none_graph():     return _base(2, "none", True)
def tp2_default_eager():  return _base(2, "default", False)
def tp2_default_graph():  return _base(2, "default", True)
def tp2_full_eager():     return _base(2, "full", False)
def tp2_full_graph():     return _base(2, "full", True)


# Three extras: micro-batch size, async TP, activation offload
def tp1_none_eager_b2():  return _base(1, "none", False, batch=2)
def tp1_offload_graph():  return _tune(llama3_8b_activation_offload(SEQ_LEN), graph=True)
def tp2_none_asynctp():
    cfg = _base(2, "none", False)
    return apply_transforms(cfg, [
        AsyncTensorParallelTransform(enable_sequence_parallel=True, disable_inplace_wgrad_accum=True),
    ])
