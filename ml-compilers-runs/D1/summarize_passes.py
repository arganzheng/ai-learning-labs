import gzip
from pathlib import Path
import re
import subprocess
import sys

path = Path(sys.argv[1])
dump = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
headers = list(re.finditer(r"^// -----// IR Dump Before (\w+):.*$", dump, re.M))
start = next(i for i, header in enumerate(headers) if header[1] == "ConvertTritonToTritonGPU")
stop = next(i for i, header in enumerate(headers) if header[1] == "TritonGPUAllocateWarpGroups") - 1


def expand(encoding, aliases):
    return re.sub(r"#\w+", lambda match: expand(aliases[match[0]], aliases)
                  if match[0] in aliases else match[0], encoding)


def hardware_map(tensor, encoding):
    result = subprocess.run([sys.argv[2], "--use-hw-view", "-t", f"tensor<{tensor}>", "-l", encoding],
                            stdout=subprocess.PIPE, text=True, check=True)
    header, _, mapping = result.stdout.partition("\n")
    if not mapping or not header.startswith("Print layout attribute: "):
        raise ValueError(f"Missing hardware map for {tensor}: {encoding}")
    return result.stdout, mapping


for i in range(start, stop):
    after = dump[headers[i + 1].end():headers[i + 2].start()]
    after = after.split("// -----// SoftwarePipeliner internal IR Dump", 1)[0]
    ops = [line.strip() for line in after.splitlines() if " = ttg.convert_layout " in line]
    aliases = dict(re.findall(r"^(#\w+) = (.+)$", after, re.M))
    pairs = []
    for op in ops:
        types = op.split(" : tensor<", 1)[1].split(" -> tensor<")
        src, dst = (ty.split(" loc(", 1)[0].rsplit(">", 1)[0].split(", #", 1)[1] for ty in types)
        src, dst = (expand("#" + attr, aliases) for attr in (src, dst))
        pairs.append((op, src, dst))
    different = sum(src != dst for _, src, dst in pairs)
    print(f"{i - start + 1:02d} {headers[i][1]}: {len(ops)} total, {different} with different encodings")
    for op, src, dst in pairs:
        print(f"  {op}\n    source: {src}\n    destination: {dst}")
    if headers[i][1] == "TritonGPUCoalesce":
        different_maps = 0
        with Path("coalesce-hardware-maps.txt").open("w") as raw:
            for op, src, dst in pairs:
                tensor = op.split(" : tensor<", 1)[1].split(", #", 1)[0]
                src_raw, src_map = hardware_map(tensor, src)
                dst_raw, dst_map = hardware_map(tensor, dst)
                raw.write(src_raw)
                raw.write(dst_raw)
                different_maps += src_map != dst_map
                print(f"  {op.split(' = ', 1)[0]}: hardware maps {'differ' if src_map != dst_map else 'match'}")
        print(f"  Coalesce: {different_maps}/{len(pairs)} different hardware maps")
