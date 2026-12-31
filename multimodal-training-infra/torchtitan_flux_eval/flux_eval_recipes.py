"""torchtitan v0.5.0 的 FLUX 评测配方：带验证的训练、异步评测的训练与评测。

按配置类写，没有在 GPU 上跑过。放到 torchtitan 仓库根目录，用 MODULE=flux_eval_recipes 选用。
"""
import os
from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader
from torchtitan.models.flux.data import (
    DATASETS,
    FluxCollator,
    FluxValidationDatasetConfig,
)
from torchtitan.models.flux.trainer import Inference
from torchtitan.models.flux.validator import FluxValidator, SamplingConfig
from torchtitan_recipes.models.flux import flux_dev


def flux_dev_val():
    config = flux_dev()
    dataset = DATASETS["coco-validation"]
    dataset = replace(dataset, processor=replace(dataset.processor, img_size=256))
    config.checkpointer = CheckpointManager.Config(interval=1000)
    config.validator = FluxValidator.Config(
        freq=1000,
        steps=12,
        sampling=SamplingConfig(
            enable_classifier_free_guidance=True,
            classifier_free_guidance_scale=5.0,
            denoising_steps=50,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=FluxValidationDatasetConfig(dataset=dataset),
            collator=FluxCollator.Config(),
            streaming_shuffle_buffer_size=128,
        ),
        save_img_count=50,
        save_img_folder="img",
    )
    return config


def flux_dev_async_train():
    """训练：只算验证 loss，每 1000 步异步存 checkpoint。"""
    config = flux_dev_val()
    config.validator.save_img_count = 0
    config.checkpointer = CheckpointManager.Config(
        interval=1000,
        async_mode="async",
        last_save_model_only=False,
    )
    return config


def flux_dev_async_eval():
    """评测：只加载模型，按 prompt 文件生成。"""
    config = flux_dev()
    config.checkpointer = CheckpointManager.Config(
        load_only=True,
        exclude_from_loading=["optimizer", "lr_scheduler", "dataloader"],
    )
    config.inference = Inference(
        prompts_path=os.environ["EVAL_PROMPTS"],
        save_img_folder=os.environ["EVAL_OUT"],
        local_batch_size=16,
        img_size=256,
        sampling=SamplingConfig(
            enable_classifier_free_guidance=True,
            classifier_free_guidance_scale=5.0,
            denoising_steps=50,
        ),
    )
    return config
