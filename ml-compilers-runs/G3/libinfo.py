from importlib import metadata
import inspect
from pathlib import Path
from pprint import pprint
import re
import subprocess

import tvm
import tvm_ffi
from tvm import support


if tvm.__version__ != "0.26.0":
    raise RuntimeError(f"Expected TVM 0.26.0, got {tvm.__version__}")
print(f"TVM {tvm.__version__}", flush=True)
pprint(support.libinfo(), sort_dicts=False)
dist = metadata.distribution("apache-tvm")
print(f"Wheel package: {dist.metadata['name']}=={dist.version}")
print(dist.read_text("WHEEL"), end="")
print(f"libinfo implementation: {support.libinfo.__module__}")
print(inspect.getsource(support.libinfo), end="")
print(f"Native support.GetLibInfo registered: {tvm_ffi.get_global_func('support.GetLibInfo', allow_missing=True) is not None}")
names = tvm_ffi.registry.list_global_func_names()
print("Runtime registrations matching MLIR:", sorted(n for n in names if "mlir" in n.lower()))
print("Wheel paths matching MLIR:", sorted(str(p) for p in dist.files if "mlir" in str(p).lower()))
for path in sorted(Path(tvm.__file__).parent.rglob("*.so")):
    if not re.match(r"libtvm", path.name):
        continue
    print(f"Dynamic section: {path}", flush=True)
    subprocess.run(["readelf", "-d", path], check=True)
    sym = subprocess.run(["nm", "-D", "-C", path], check=True, stdout=subprocess.PIPE, text=True)
    hits = [s for s in sym.stdout.splitlines() if re.search(r"\bmlir(?:::|\b)", s, re.I)]
    print("Dynamic symbols matching MLIR:", hits)
    with subprocess.Popen(["strings", path], stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        print("Binary strings matching MLIR:")
        for line in proc.stdout:
            if "mlir" in line.lower():
                print(line, end="")
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
