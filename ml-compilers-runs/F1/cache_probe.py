from pathlib import Path
import sys

import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile, make_backend
from triton.runtime.jit import create_function_from_signature


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask)
    y = tl.load(y_ptr + offset, mask)
    tl.store(out_ptr + offset, x + y, mask)


class AlignedFP32:
    dtype = tl.float32

    def __init__(self, address):
        self.address = address

    def data_ptr(self):
        return self.address


target = GPUTarget("cuda", 80, 32)
backend = make_backend(target)
binder = create_function_from_signature(add_kernel.signature, add_kernel.params, backend)


def request(label, n_elements, block_size):
    args, specialization, binder_opts = binder(*(AlignedFP32(v) for v in (4096, 8192, 12288)),
                                               n_elements, block_size)
    options, sig, constants, attrs = add_kernel._pack_args(backend, {}, args, specialization, binder_opts)
    src = ASTSource(add_kernel, sig, constants, attrs)
    root = Path(knobs.cache.dir)
    old = set(root.iterdir()) if root.is_dir() else set()
    print(f"{label}: n={n_elements} BLOCK_SIZE={block_size} specialization={specialization}", flush=True)
    print(f"source_hash={src.hash()}", flush=True)

    def listener(*, src, metadata, metadata_group, times, cache_hit):
        group_file = Path(metadata_group[f"{src.name}.json"])
        directory = group_file.parent
        print(f"cache_hit={cache_hit} new_directory={directory not in old} directory={directory}")
        for file in sorted(directory.iterdir()):
            print(f"  {file.name}")
            if not cache_hit and label in {"first", "block", "unaligned"} and file.suffix != ".cubin":
                out = Path(f"{label}-{file.name}")
                out.write_bytes(file.read_bytes())

    knobs.compilation.listener = listener
    return compile(src, target=target, options=options.__dict__)


if __name__ == "__main__":
    cases = {
        "first": (98432, 1024),
        "same": (98432, 1024),
        "block": (98432, 512),
        "unaligned": (98433, 512),
        "new-process": (98432, 1024),
    }
    for label in sys.argv[1:]:
        request(label, *cases[label])
