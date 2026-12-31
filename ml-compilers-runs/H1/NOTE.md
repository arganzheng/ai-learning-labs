# H1 — v3.8.0 provenance and good binary
PR #10646 merge 3bb23dde71a3679f0ae3e9c1be6dcae1f4bff462 is an ancestor of v3.8.0 (c01b6774b1865984607d89d89d3a10833de92037); the complete patch reverse-checks and the upstream test is 33 lines.
Saved the already-built triton-opt outside the delivery repository before the revert; standalone FileCheck exit 0 and upstream lit PASS (1/1).
The full configure/build was 293.84 s and 642,576,384 bytes on disk (613 MiB as printed by du). This confirms the fixed baseline described in the task.
