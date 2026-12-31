import gzip
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
dump = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
snapshots = re.split(r"^// -----// IR Dump Before (\w+):[^\n]*\n", dump, flags=re.M)
passes = list(zip(snapshots[1::2], snapshots[2::2]))
for occurrence, i in enumerate((i for i, (name, _) in enumerate(passes)
                                if name == "TritonGPURemoveLayoutConversions"), 1):
    for label, snapshot in (("before", passes[i][1]), ("after", passes[i + 1][1])):
        Path(f"rml-{occurrence}-{label}.ttgir").write_text(snapshot.strip() + "\n")
