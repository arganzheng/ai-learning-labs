from pathlib import Path


layouts = {
    "blocked": "#ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>",
    "mma": "#ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>",
}
for name, encoding in layouts.items():
    Path(f"{name}.ttgir").write_text(f"""#input = {encoding}
#output = #ttg.slice<{{dim = 1, parent = #input}}>
module attributes {{"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:80"}} {{
  tt.func public @reduce_{name}(%x: tensor<128x64xf32, #input>, %ptrs: tensor<128x!tt.ptr<f32>, #output>) {{
    %sum = "tt.reduce"(%x) <{{axis = 1 : i32}}> ({{
    ^bb0(%a: f32, %b: f32):
      %c = arith.addf %a, %b : f32
      tt.reduce.return %c : f32
    }}) : (tensor<128x64xf32, #input>) -> tensor<128xf32, #output>
    tt.store %ptrs, %sum : tensor<128x!tt.ptr<f32>, #output>
    tt.return
  }}
}}
""")
