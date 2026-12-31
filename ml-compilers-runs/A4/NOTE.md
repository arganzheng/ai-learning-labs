# A4 — What actually changed under O2
Ran `opt -O2 -print-changed -S` on the P01 `sum.O0.ll` and kept the complete trace and final IR.
There are 33 changed pass instances across 18 distinct pass names; `changed-pass-headers.txt` lists all instances in order, excluding omitted banners.
SROA promotes the allocas; PromotePass itself reports no change, agreeing with P02's explanation. LoopVectorizePass changes the loop; InlinerPass and LICMPass are no-ops for this plain sum.
P02 gives no numeric baseline for the changed-pass count.
