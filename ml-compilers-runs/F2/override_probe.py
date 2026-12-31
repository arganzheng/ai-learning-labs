from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "F1"))
from cache_probe import request


label = sys.argv[1]
kernel = request(label, 98432, 1024)
Path(f"{label}.ptx").write_text(kernel.asm["ptx"])
