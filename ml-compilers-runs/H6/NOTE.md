# H6 — Reproduce the wrong load address

Built Triton v3.8.0 at `c01b6774b1865984607d89d89d3a10833de92037` with the pinned LLVM package (`5f07f818b51b786b0a87b4e514882600ecba112f`). The full CPU-only build took 845.12 s with GCC; the source was clean afterward. Reverted only the C++ hunk in `RemoveLayoutConversions.cpp` and rebuilt `triton-opt` in 54.04 s. Both binaries exit 0 on the fixture; the upstream lit test passes with the good binary.

The `remsi`/`divsi` input is the historical PR fixture from commit `ec5df7d42adc69c6bf9d7a4687a7f38389ac1ad0`, saved as `remsi-fixture.mlir`; raw API responses and provenance are retained. A wrong bad output is selected during the sweep and saved as `bad.after.mlir`; `after.diff` compares it with the good output. The bad pass exits 0 but omits `arith.remsi`, reusing the div-derived term in the load address. The full SSA trace is in `ssa-trace.txt`.

For row = 200, the input constants are 192 (mod/divisor) and 128 (offset multiplier): `200 / 192 = 1`, `200 % 192 = 8`. Good address offset is `1 * 128 + 8 = 136`; bad address offset is `1 * 128 + 1 * 128 = 256`. The loop constants are `0..128` with step 8; the lane range is 0..64 and the mask constant is 40328.

Each setting ran 20 times. `summary.tsv` counts FileCheck failures against the fixture checks; `runs.tsv` has every run and `runs.tar.gz` retains raw per-run stdout/stderr:

| input | setting | good wrong | bad wrong |
|---|---|---:|---:|
| remsi | default | 0/20 | 1/20 |
| remsi | `--mlir-disable-threading` | 0/20 | 3/20 |
| remsi | `--mlir-print-ir-before-all` | 0/20 | 1/20 |
| checked-in lit input | default | 0/20 | 2/20 |
| checked-in lit input | `--mlir-disable-threading` | 0/20 | 0/20 |
| checked-in lit input | `--mlir-print-ir-before-all` | 0/20 | 5/20 |

No variation cause is asserted; only the observed counts are reported.
