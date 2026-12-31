# A1 — Single passes
Ran all five standalone LLVM IR inputs from P01 §6 using its exact `opt` pass commands.
InstCombine reduced `@f` to a shift and return; EarlyCSE removed the duplicate multiply and add in `@g`; DCE removed `%unused`.
LICM moved `%inv` to `entry`; inlining replaced the `@sq` call with `%r.i`. All five effects match P01.
The CSE section calls the output GVN, but its actual command is `-passes=early-cse`, which was used here.
