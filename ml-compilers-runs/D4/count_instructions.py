from collections import Counter
from pathlib import Path
import re
import sys


print("case\trounds\tbarriers\tshared stores by opcode\tshuffles\tglobal stores by opcode")
for arg in sys.argv[1:]:
    path = Path(arg)
    ir = path.read_text()
    store = r"st\.shared[\w:.]*|nvvm\.stmatrix"
    barrier = r"(?m)^\s*nvvm\.barrier\b"
    phases = re.split(barrier, ir)
    per_phase = [len(re.findall(store, phase)) for phase in phases]
    barrier_count = len(phases) - 1
    rounds = sum(n > 0 for n in per_phase)
    if [n > 0 for n in per_phase] != [i % 2 == 0 for i in range(2 * rounds)] + ([False] if not rounds else []):
        raise ValueError(f"Unexpected shared-store and barrier sequence in {path}: {per_phase}")
    shared = dict(Counter(re.findall(store, ir)))
    shuffles = len(re.findall(r"shfl\.sync\.[a-z]+", ir))
    global_stores = dict(Counter(re.findall(r"st\.global[\w.]*", ir)))
    print(path.name.removesuffix(".llvm.mlir"), rounds, barrier_count, shared, shuffles, global_stores, sep="\t")
