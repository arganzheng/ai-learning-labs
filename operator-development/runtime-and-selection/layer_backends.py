"""vLLM v0.35.0 启动时在 INFO 级打印的「各层选中了谁」长什么样。

直接调用 vLLM 源码里的格式函数（vllm/model_inspection.py，只依赖 torch，不用安装 vLLM）。
层名和选中的类按文章的例子填：Llama 3 8B 的 GPTQ 4 bit 版本，一张 H100。不启动 vLLM，不启动 GPU kernel。

依赖：torch（CPU 即可）+ 一份 vLLM v0.35.0 的源码。
运行：python layer_backends.py <vLLM 源码目录>
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("model_inspection", Path(sys.argv[1]) / "vllm/model_inspection.py")
mi = importlib.util.module_from_spec(spec)
sys.modules["model_inspection"] = mi
spec.loader.exec_module(mi)

LAYERS = range(32)
linear = [f"model.layers.{i}.{m}" for i in LAYERS
          for m in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")]
rows = [
    mi.LayerBackend("attention", "FLASH_ATTN", (), tuple(f"model.layers.{i}.self_attn.attn" for i in LAYERS)),
    mi.LayerBackend("linear", "unquantized", (("w", "bfloat16"),), ("model.embed_tokens", "lm_head")),
    mi.LayerBackend("linear", "MacheteLinearKernel", (), tuple(linear)),
]
print("Backends selected for LlamaForCausalLM (<模型名>):")
print(mi.format_layer_backends(rows))
