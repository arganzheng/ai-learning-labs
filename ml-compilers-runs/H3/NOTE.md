# H3 — Pass IR and SSA comparison
Both before-pass dumps are byte-identical; the authoritative after-pass pair and diff use the captured H1/H2 FileCheck inputs.
Good: %4 feeds the comparison while %8 = tt.addptr %7, %6 feeds tt.load %8 (result %9). Failing run: the shared %3 broadcast feeds both the comparison and %6 = tt.addptr %5, %3; tt.load %6 returns %7.
The input's two broadcasts read the same %arg1. The regression proves a different SSA def-use chain and the missing broadcast, not a numerically wrong address or value for this fixture.
The separate direct replay and instrumented replay both had two broadcasts even on the reverted binary. Those raw controls are retained; the differing output was observed in H2 and H4, not on every invocation.
