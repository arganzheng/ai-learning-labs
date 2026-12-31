import gzip
from pathlib import Path
import re


def report(ir):
    loop = re.search(r"(?m)^([ \t]+).* = scf\.for .*", ir)
    end = re.search(r"(?m)^" + loop[1] + r"}", ir[loop.end():])
    for label, section in zip(("prologue", "loop", "epilogue"),
                              (ir[:loop.start()], ir[loop.start():loop.end() + end.start()],
                               ir[loop.end() + end.end():])):
        waits = re.findall(r"ttg.async_wait.*\{num = (\d+)", section)
        print(f"  {label}: {section.count('ttg.async_copy_global_to_local')} async copies, "
              f"{section.count('ttg.async_commit_group')} commit groups, waits={waits}")
        for alloc in re.findall(r"(?m)^.*ttg.local_alloc.*$", section):
            print(alloc)


for stages in range(1, 5):
    stem = f"stages-{stages}"
    path = Path(f"{stem}.dump.txt")
    dump = path.read_text() if path.exists() else gzip.open(f"{path}.gz", "rt").read()
    markers = list(re.finditer(r"^// -----// (?:IR Dump Before .*|SoftwarePipeliner internal IR Dump After: (\w+))\n",
                               dump, re.M))
    for current, following in zip(markers, markers[1:]):
        if current[1] in ("LowerLoops", "ExpandLoops"):
            Path(f"{stem}.{current[1]}.ttgir").write_text(dump[current.end():following.start()])
    expanded = next(i for i, marker in enumerate(markers) if marker[1] == "ExpandLoops")
    after_pipeline, next_pass = markers[expanded + 1:expanded + 3]
    pipeline = dump[after_pipeline.end():next_pass.start()]
    Path(f"{stem}.Pipeline.ttgir").write_text(pipeline)
    final = Path(f"{stem}.ttgir").read_text()
    print(f"num_stages={stages}")
    print("after Pipeline")
    report(pipeline)
    print("final TTGIR")
    report(final)
