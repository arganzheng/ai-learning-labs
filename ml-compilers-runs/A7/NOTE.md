# A7 — gfx942 vector add
Lowered a one-float-per-thread vadd using `llc -O2 -march=amdgcn -mcpu=gfx942`; the index is `128 * workgroup_id.x + workitem_id.x`, with a size-128 workgroup.
The emitted index calculation uses shift 7, not the shift 8 in P02's example. The exec-mask branch and explicit waits are present as in P02.
All four resource values match P02: TotalNumSgprs 15, NumVgprs 8, ScratchSize 0, Occupancy 8. These are AMDGPU `llc` comments, not PTX or measured data.
