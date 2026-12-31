from pathlib import Path


def write_case(name, version, instr_shape, warps, destination, dtype):
    dest = ("#ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>" if destination == "dot"
            else "#ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>")
    Path(f"{name}.mlir").write_text(f"""#mma = #ttg.nvidia_mma<{{versionMajor = {version}, versionMinor = 0, warpsPerCTA = {warps}, instrShape = {instr_shape}}}>
#dst = {dest}
module attributes {{"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:80"}} {{
  tt.func public @{name}(%p: tensor<128x64x{dtype}, #mma>, %ptrs: tensor<128x64x!tt.ptr<{dtype}>, #dst>) {{
    %0 = ttg.convert_layout %p : tensor<128x64x{dtype}, #mma> -> tensor<128x64x{dtype}, #dst>
    tt.store %ptrs, %0 : tensor<128x64x!tt.ptr<{dtype}>, #dst>
    tt.return
  }}
}}
""")


write_case("mma2_dot_41_f16", 2, [16, 8], [4, 1], "dot", "f16")
write_case("mma2_blocked_41_f16", 2, [16, 8], [4, 1], "blocked", "f16")
write_case("mma2_dot_22_f16", 2, [16, 8], [2, 2], "dot", "f16")
write_case("mma3_blocked_41_f32_requested", 3, [16, 8], [4, 1], "blocked", "f32")
write_case("mma2_blocked_41_f32", 2, [16, 8], [4, 1], "blocked", "f32")
