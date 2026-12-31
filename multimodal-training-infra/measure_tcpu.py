"""量一个 cc12m-wds 分片的每样本 CPU 时间（与 torchtitan v0.5.0 的 _process_cc12m_image 同样的处理），算数据加载 worker 数。

hf download pixparse/cc12m-wds cc12m-train-0000.tar --repo-type dataset --local-dir .
python measure_tcpu.py cc12m-train-0000.tar
"""
import io
import math
import sys
import tarfile
import time

import numpy as np
import torch
from PIL import Image
from transformers import CLIPTokenizer, T5Tokenizer

rng = np.random.default_rng(42)


def process(img, size=256):
    w, h = img.size
    if w < size or h < size:
        return None
    if w >= h:
        nw, nh = math.ceil(size / h * w), size
        img = img.resize((nw, nh))
        left = int(rng.integers(0, nw - size + 1))
        img = img.crop((left, 0, left + size, size))
    else:
        nw, nh = size, math.ceil(size / w * h)
        img = img.resize((nw, nh))
        top = int(rng.integers(0, nh - size + 1))
        img = img.crop((0, top, size, top + size))
    img = img.convert("RGB")
    return torch.tensor(np.array(img).transpose((2, 0, 1))).float() / 255.0 * 2.0 - 1.0


def main(tar_path, n=500, batch=32, t_step=3.78):
    t5 = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
    clip = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    samples = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            samples.setdefault(key, {})[ext] = tf.extractfile(m).read()
            if len(samples) > n:
                break
    keys = [k for k, v in samples.items() if "jpg" in v and "txt" in v][:n]
    kept = 0
    t0 = time.perf_counter()
    for k in keys:
        img = process(Image.open(io.BytesIO(samples[k]["jpg"])))
        txt = samples[k]["txt"].decode()
        t5(txt, max_length=512, padding="max_length", truncation=True, return_tensors="pt")
        clip(txt, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
        kept += img is not None
    t_cpu = (time.perf_counter() - t0) / len(keys)
    print(f"samples={len(keys)} kept={kept} dropped={len(keys) - kept}")
    print(f"t_cpu={t_cpu * 1e3:.1f} ms/sample")
    print(f"W >= B*t_cpu/t_step = {batch * t_cpu / t_step:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
