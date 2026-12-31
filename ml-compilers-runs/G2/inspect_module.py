from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import tvm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "G1"))
from primfunc import build_cpu, compare, numpy_inputs


def inspect(lib, fmt):
    with Path(f"inspect-{fmt}.stdout.txt").open("w") as out, Path(f"inspect-{fmt}.stderr.txt").open("w") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                source = lib.inspect_source(fmt)
            except Exception:
                traceback.print_exc()
                return None
    Path(f"module.{fmt}").write_text(source)
    return source


def run_case(name, lib, args, valid=False):
    with Path(f"{name}.stdout.txt").open("w") as out, Path(f"{name}.stderr.txt").open("w") as err:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                lib(*args)
            except Exception as exc:
                traceback.print_exc()
                if valid:
                    raise
                print(f"{name}: rejected ({type(exc).__name__})")
            else:
                print(f"{name}: accepted")
                if not valid:
                    raise AssertionError(f"{name} unexpectedly accepted")


lib = build_cpu()
llvm = inspect(lib, "ll")
inspect(lib, "c")
if llvm is None:
    raise RuntimeError("LLVM source unavailable; see inspect-ll.stderr.txt")
entry = re.search(r'(?ms)^define\b[^\n]*@__tvm_ffi_main\([^\n]*\{\n.*?^\}\n', llvm)
if entry is None:
    raise RuntimeError("No __tvm_ffi_main definition in module.ll")
Path("ffi-entry.ll").write_text(entry[0])
print(entry[0].splitlines()[0])
print(f"Module LLVM lines={len(llvm.splitlines())}; entry lines={len(entry[0].splitlines())}")

cpu = tvm.cpu(0)
a, b = numpy_inputs()
A = tvm.runtime.tensor(a, cpu)
B = tvm.runtime.tensor(b, cpu)
C = tvm.runtime.empty(a.shape, "float32", cpu)
run_case("correct", lib, (A, B, C), valid=True)
compare(C.numpy(), a, b)
run_case("wrong-shape", lib, (tvm.runtime.tensor(a[:-1].copy(), cpu), B, C))
run_case("wrong-dtype", lib, (tvm.runtime.tensor(a.astype(np.float64), cpu), B, C))
run_case("too-few", lib, (A, B))
