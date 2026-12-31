# A3 — O2 pipeline and IR dumps
Printed the full `default<O2>` pipeline as in P02 and captured the unfiltered `-O2 -print-after-all` output on the P01 `sum.O0.ll`.
`awk -F, '{print NF}' pipeline.stdout.txt` counts 119 comma-separated pipeline entries, matching P02.
`rg -c '^; \*\*\* IR Dump After ' print-after-all.stderr.txt` counts 124 dump headers, two fewer than the post's 126. The post's unanchored pattern also counts 124.
