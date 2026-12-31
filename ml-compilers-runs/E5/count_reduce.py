from collections import Counter
from pathlib import Path
import re


for name in ("source", "blocked", "mma"):
    ir = Path(f"{name}.llir").read_text()
    ptx = Path(f"{name}.ptx").read_text()
    shared_start = ir.index("st.shared")
    shuffled = set()
    counts = Counter()
    for match in re.finditer(r"(?m)^\s*(?:(%\w+) = )?(.*)$", ir):
        dst, op = match.groups()
        if "call " in op and "@llvm.nvvm.shfl.sync" in op:
            shuffled.add(dst)
            phase = "warp" if match.start() < shared_start else "cross-warp"
            counts[phase + " shuffles"] += 1
        elif op.startswith("bitcast ") and set(re.findall(r"%\w+", op)) & shuffled:
            shuffled.add(dst)
        elif op.startswith("fadd float "):
            uses_shuffle = bool(set(re.findall(r"%\w+", op)) & shuffled)
            phase = ("warp" if match.start() < shared_start else "cross-warp") if uses_shuffle else "thread"
            counts[phase + " adds"] += 1
    print(name)
    for phase in ("thread", "warp", "cross-warp"):
        print(f"  {phase}: {counts[phase + ' adds']} adds; {counts[phase + ' shuffles']} shuffles")
    for label, pattern in (
        ("shared stores", r"\bcall\b.*st\.shared"),
        ("shared loads", r"\bload\b.*ptr addrspace\(3\)"),
        ("barriers", r"\bcall\b.*@llvm\.nvvm\.barrier"),
    ):
        print(f"  {label}: {len(re.findall(pattern, ir))}")
    offsets = Counter(int(n) for n in re.findall(r"shfl\.sync\.bfly[^;]*,\s*(\d+)\s*,\s*\d+\s*,\s*-?\d+;",
                                                ptx))
    print(f"  PTX butterfly offsets: {dict(sorted(offsets.items()))}")
