"""train-ledger / runs/titan/ledger_llama3_1b.py -- Llama 3.2 1B shape, 8 GPUs: FSDP 4 x TP 2.

Run from the torchtitan repo root:
    NGPU=8 MODULE=runs.titan.ledger_llama3_1b CONFIG=llama3_1b_fsdp4_tp2 ./run_train.sh
"""
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity


def llama3_1b_fsdp4_tp2() -> Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=4,
        tensor_parallel_degree=2,
        enable_sequence_parallel=True,
        fsdp_reshard_after_forward="default",    # no PP -> reshard after forward -> 3N
    )
    # 16 layers, dim 2048, 32/8 heads, ffn 8192, vocab 128256; layouts depend on parallelism
    model = build_model_config("1B", seq_len=8192, parallelism=parallelism)
    num_tokens = 2 * model.max_context_length    # x FSDP 4 = 8 sequences of 8192 tokens per step
    return Trainer.Config(
        model=model,
        parallelism=parallelism,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        precision=PrecisionConfig(
            dtype="float32",                     # sharded params stay fp32 = master copy
            param_dtype="bfloat16",              # all-gather / compute in bf16
            reduce_dtype="float32",              # reduce-scatter in fp32
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4, weight_decay=0.1)],
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=10, decay_type="cosine", min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=num_tokens, steps=50),
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(num_tokens),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        ),
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
        metrics=MetricsProcessor.Config(
            log_freq=1, loggers=[TensorBoardLogger.Config()], save_tb_folder="tb/titan",
        ),
        profiler=Profiler.Config(trace=KinetoTraceProfiler.Config(freq=20, warmup=1, active=2)),
    )
