# H2 — Source-only revert
Temporarily reverse-applied only the C++ hunk from #10646 and used Ninja to build target triton-opt. Kept the upstream test unchanged; restored the source and original executable afterward.
Ninja compiled one object and ran two link steps in 8.47 s; the build tree used 642,592,768 bytes on disk (613 MiB), versus the original 642,576,384 bytes (613 MiB) and 293.84 s. Host: 8 cores, 31 GiB RAM.
The bad binary completed the pass but standalone FileCheck exit 1 and upstream lit FAIL (1/1): the second tt.broadcast was missing. This is the expected structural regression; full diagnostics are retained.
