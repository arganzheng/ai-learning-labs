import gzip
from pathlib import Path
import re
import sys


stem = sys.argv[1]
path = Path(f"{stem}.dump.txt")
if path.exists():
    dump = path.read_text()
elif Path(f"{path}.gz").exists():
    with gzip.open(f"{path}.gz", "rt") as stream:
        dump = stream.read()
else:
    sys.exit(0)
markers = list(re.finditer(
    r"^// -----// (?:IR Dump (?:Before|After) (\w+)(?: Failed)?:.*|(?:SoftwarePipeliner|WarpSpec) internal IR Dump After: (\w+))\n",
    dump, re.M))
occurrences = {}
for i, marker in enumerate(markers):
    name = marker[2]
    if marker[1] == "TritonGPUPipeline":
        name = "scheduled"
    elif marker[1] and ("WarpSpecialization" in marker[1] or "TMALowering" in marker[1]):
        prefix = "failed" if marker[0].startswith("// -----// IR Dump After ") else "before"
        name = f"{prefix}-{marker[1]}"
    if name:
        occurrences[name] = occurrences.get(name, 0) + 1
        suffix = f"-{occurrences[name]}" if occurrences[name] > 1 else ""
        end = markers[i + 1].start() if i + 1 < len(markers) else len(dump)
        Path(f"{stem}.{name}{suffix}.ttgir").write_text(dump[marker.end():end])
