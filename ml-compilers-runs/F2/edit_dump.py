from pathlib import Path
import os


root = Path(os.environ["TRITON_DUMP_DIR"])
(dump,) = root.glob("*/add_kernel.ttgir")
for path in sorted(dump.parent.iterdir()):
    print(path)
    if path.suffix in {".ttir", ".llir", ".ptx"}:
        Path(f"dumped{path.suffix}").write_bytes(path.read_bytes())
baseline = dump.read_bytes()
assert baseline.count(b"arith.addf") == 1
Path("dumped.ttgir").write_bytes(baseline)
patched = baseline.replace(b"arith.addf", b"arith.subf", 1)
Path("override.ttgir").write_bytes(patched)
override = Path(os.environ["TRITON_OVERRIDE_DIR"]) / dump.parent.name
override.mkdir(parents=True, exist_ok=True)
(override / dump.name).write_bytes(patched)
print(f"Dumped {dump}; placed edit at {override / dump.name}")
