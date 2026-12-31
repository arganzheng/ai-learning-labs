# H4 — Bisect the upstream regression pipeline
P13's prefix/suffix method was applied to the PR fixture's actual one-pass RUN line, not to the unrelated 72-dump matmul example.
k=0 (no bad passes; run RemoveLayoutConversions with good): PASS. k=1 (bad RemoveLayoutConversions; good parses and verifies, no remaining passes): FAIL.
The transition is at pass 1 (one-based), TritonGPURemoveLayoutConversions. The endpoint FileCheck is the structural CPU oracle; no kernel was launched.
