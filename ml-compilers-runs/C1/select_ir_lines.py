import re
import sys
from pathlib import Path


def show_initializers(path):
    lines = path.read_text().splitlines()
    loop_index, loop = next((i, line) for i, line in enumerate(lines) if " = scf.for " in line)
    initializers = re.findall(r"(%[\w.]+) = (%[\w.]+)", loop.split("iter_args(", 1)[1])
    a_init, _, acc_init = (value for _, value in initializers)
    definitions = {}
    for i, line in enumerate(lines[:loop_index]):
        match = re.match(r"\s*(%[\w.]+) = (.*)", line)
        if match:
            definitions[match[1]] = (i, match[2])

    def collect(value, predicate, selected):
        if value not in definitions:
            return
        i, expression = definitions[value]
        if i not in selected and predicate(value, expression):
            selected.add(i)
            for operand in re.findall(r"%[\w.]+", expression):
                collect(operand, predicate, selected)

    print(f"=== {path.name} ===")
    for label, initial, predicate in (
        ("a_ptrs", a_init, lambda name, expr: name == a_init or name.startswith("%a_ptrs")),
        ("acc", acc_init, lambda name, expr: name == acc_init or "arith.constant" in expr),
    ):
        print(f"{label} initializer: {initial}")
        selected = set()
        collect(initial, predicate, selected)
        for i in sorted(selected):
            print(f"{i + 1}: {lines[i]}")
    print(f"{loop_index + 1}: {loop}")
    print()


for arg in sys.argv[1:]:
    show_initializers(Path(arg))
