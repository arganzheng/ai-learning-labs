from pathlib import Path


tensor = "tensor<128xf32, #blocked>"
buffer = "!ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>"
parent = "!ttg.memdesc<1x128xf32, #shared, #ttg.shared_memory, mutable>"


def alloc(name):
    return f"%{name} = ttg.local_alloc : () -> {buffer}"


def store(value, dst):
    return f"ttg.local_store %{value}, %{dst} : {tensor} -> {buffer}"


def load(value, src):
    return f"%{value} = ttg.local_load %{src} : {buffer} -> {tensor}"


def write(name, ops):
    block = "\n".join(f"    {op}" for op in ops)
    Path(f"{name}.mlir").write_text(f"""#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
module attributes {{"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"}} {{
  tt.func @membar(%x: {tensor}, %y: {tensor}, %z: {tensor}) -> ({tensor}, {tensor}) {{
{block}
    tt.return %p, %q : {tensor}, {tensor}
  }}
}}
""")


p10 = [store("x", "A"), store("y", "B"), load("p", "A"), store("z", "A"), load("q", "B")]
write("distinct", [alloc("A"), alloc("B"), *p10])
write("alias", ["%c0 = arith.constant 0 : i32", f"%base = ttg.local_alloc : () -> {parent}",
                *(f"%{name} = ttg.memdesc_index %base[%c0] : {parent} -> {buffer}" for name in ("A", "B")), *p10])
write("reused", [alloc("A"), store("x", "A"), load("p", "A"), store("z", "A"),
                 f"ttg.local_dealloc %A : {buffer}", alloc("B"), store("y", "B"), load("q", "B")])
