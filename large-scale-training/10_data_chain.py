"""《训练数据管线》：样本 61 从样本号到 token，用 Megatron Core 的数据类在 CPU 上实跑。

用法：python 10_data_chain.py --megatron <Megatron-LM core_v0.21.0 源码目录>
需要 torch、numpy 与一个 C++ 编译器（现场编译 helpers.cpp 到临时目录，不写源码目录）。
只载入 megatron/core/datasets：megatron/core/__init__.py 会拉起整个框架，用空模块绕过。"""
import argparse, atexit, importlib.util, math, os, re, shutil, subprocess, sys, sysconfig, tempfile, types
sys.dont_write_bytecode = True      # 不在 Megatron 源码目录里留 __pycache__
import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--megatron", required=True); ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args(); M = os.path.abspath(a.megatron); TMP = tempfile.mkdtemp(prefix="data_chain_")
atexit.register(shutil.rmtree, TMP, ignore_errors=True)

# ---------- 载入数据类 ----------
def module(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

for n in ("megatron", "megatron.core"):
    module(n).__path__ = [os.path.join(M, *n.split("."))]
module("megatron.core.utils", log_single_rank=lambda *x, **k: None)
module("megatron.core.tokenizers", MegatronTokenizerBase=object)
module("megatron.core.safe_globals", safe_numpy_load=lambda f, **k: np.load(f, **k))
so = os.path.join(TMP, "helpers_cpp.so")
inc = [f"-I{p}" for p in [os.path.join(torch.__path__[0], "include"), sysconfig.get_paths()["include"], np.get_include()]]
link = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
subprocess.run(["c++", "-O3", "-shared", "-std=c++17", "-fPIC", *inc, os.path.join(M, "megatron/core/datasets/helpers.cpp"), "-o", so, *link], check=True)
spec = importlib.util.spec_from_file_location("megatron.core.datasets.helpers_cpp", so)
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h); sys.modules[spec.name] = h
from megatron.core.datasets.blended_dataset import BlendedDataset
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import DType, IndexedDataset, IndexedDatasetBuilder
from megatron.core.datasets.utils import Split

# ---------- 三个来源，token = 字节 ----------
EOD, TOTAL, S = 256, 96, 8
SRC = {"web": (0.5, ["gradient norm", "warm up slowly", "the loss curve", "clip at one", "attention", "sample order", "batch size"]),
       "code": (0.3, ["import torch", "x = x + 1", "for i in s:", "return loss", "def f(x):"]),
       "paper": (0.2, ["adam has two moments", "scaling laws", "mixed precision", "weight decay"])}

class Tok:
    unique_identifiers = {"t": "byte"}; vocab_size = 257; eod = EOD; pad = EOD + 1

for name, (_, docs) in SRC.items():
    b = IndexedDatasetBuilder(f"{TMP}/{name}.bin", dtype=DType.optimal_dtype(257))
    for d in docs:
        t = list(d.encode()) + [EOD]; b.add_document(np.array(t), [len(t)])
    b.finalize(f"{TMP}/{name}.idx")

def build(seed, reset=False):
    w = [v[0] for v in SRC.values()]
    c = GPTDatasetConfig(random_seed=seed, sequence_length=S, blend=([f"{TMP}/{n}" for n in SRC], w), split="1,0,0",
                         path_to_cache=f"{TMP}/cache", tokenizer=Tok(), reset_position_ids=reset, reset_attention_mask=reset, eod_mask_loss=False)
    ds = [GPTDataset(IndexedDataset(f"{TMP}/{n}"), f"{TMP}/{n}", np.arange(len(docs), dtype=np.int32),
                     math.ceil(math.ceil(TOTAL * x) * 1.005), Split.train, c) for n, (x, docs) in SRC.items()]
    return ds, BlendedDataset(ds, w, TOTAL, c)

show = lambda ts: "".join("[EOD]" if t == EOD else chr(t).replace(" ", "␣") for t in ts)
ds, bd = build(a.seed); names = list(SRC)

print("第 7 步的 8 个样本（DP = 4，每 rank 2 个）")
for i in range(56, 64):
    s, k = int(bd.dataset_index[i]), int(bd.dataset_sample_index[i]); d = ds[s]
    j = int(d.shuffle_index[k]); beg, end = d.sample_index[j].tolist(), d.sample_index[j + 1].tolist()
    docs = [int(x) for x in d.document_index[beg[0]: end[0] + 1]]
    ptr = [int(d.dataset.index.sequence_pointers[x]) for x in docs]
    toks = d._query_document_sample_shuffle_indices(k)[0].tolist()
    print(f"  {i} rank {(i - 56) // 2} {names[s]:5s} 第 {k} 个 -> shuffle {j} -> {beg}..{end} -> 文档 {docs} 起点 {ptr} -> {show(toks)}")
print("排到 61 之前各来源已取", [int((bd.dataset_index[:61] == s).sum()) for s in range(3)], "应得", [round(w * 61, 1) for w in bd.weights])
raw = open(f"{TMP}/code.bin", "rb").read()
print("code.bin", len(raw), "字节；58–70 =", np.frombuffer(raw[58:70], np.uint16).tolist(), " 0–6 =", np.frombuffer(raw[:6], np.uint16).tolist())
for reset in (False, True):
    r = build(a.seed, reset)[1][61]
    print(f"reset={reset}: position_ids {r['position_ids'].tolist()}；最后一行能看到 {(~r['attention_mask'][0, -1]).int().tolist()}")

src = open(f"{M}/megatron/training/datasets/data_samplers.py").read(); ns = {}
exec(re.search(r"class MegatronPretrainingSampler:.*?(?=\nclass )", src, re.S).group(0), ns); Sampler = ns["MegatronPretrainingSampler"]
def step(consumed, mbs, dp):
    its = [iter(Sampler(TOTAL, consumed, mbs, r, dp)) for r in range(dp)]
    return [sum((next(it) for _ in range(8 // (mbs * dp))), []) for it in its]
print("恢复 DP=4", step(56, 2, 4)); print("换 DP=8  ", step(56, 1, 8)); print("换 DP=2  ", step(56, 2, 2)); print("跳过一步 ", step(64, 2, 4))
other = build(a.seed + 1)[1]
print("换种子后，样本 56–95 里 token 相同的有", sum(bd[i]["tokens"].tolist() == other[i]["tokens"].tolist() for i in range(56, 96)), "个")
