# A2 — Sum and the inlining/LICM dependency
Clang `-O0` emitted four allocas; `mem2reg` promoted them and introduced two PHIs, matching P01. Clang `-O1` kept a scalar loop; `-O2` added a 4-lane vector loop with two wide loads per iteration.
The separate callee fixture uses `-O1 -Xclang -disable-llvm-passes` for frontend IR without the implicit `-O0` noinline attribute, then runs `mem2reg`.
In the change trace, InlinerPass replaces the call with `%mul.i = mul nsw i32 %n, %factor` in `for.body`; LICMPass moves it to `entry`. Both operands are invariant; the loop counter is not.
In the LICM-only trace, LICMPass reports no change and the call to `@scale` stays in `for.body`. This is a new fixture, not a byte-for-byte comparison with the post.
