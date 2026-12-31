#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
test -d "$H_BUILDS"
test -x "$TRITON_BUILD/bin/triton-opt"
patch="$(realpath pr-10646.patch)"
(
    cd -- "$TRITON_SRC"
    expected_tag=$(git rev-parse v3.8.0)
    test "$(git rev-parse HEAD)" = "$expected_tag"
    merge=3bb23dde71a3679f0ae3e9c1be6dcae1f4bff462
    test "$(git rev-parse --is-shallow-repository)" = false
    git merge-base --is-ancestor "$merge" "$expected_tag"
    printf 'Merge %s is an ancestor of v3.8.0 (%s).\n' "$merge" "$expected_tag"
    git apply --reverse --check "$patch"
    printf 'PR source and test patch both reverse-apply cleanly.\n'
    cmp test/TritonGPU/remove-layout-conversions-backward-remat-reuse.mlir "$OLDPWD/regression.mlir"
    wc -l test/TritonGPU/remove-layout-conversions-backward-remat-reuse.mlir
) >provenance.stdout.txt 2>provenance.stderr.txt
cp -p -- "$TRITON_BUILD/bin/triton-opt" "$GOOD"
cp -- "$TRITON_SRC/build_stats.txt" full-build-stats.txt
export LLVM_BIN H_BUILDS TRITON_BUILD TRITON_PYTHON
bash ./run-test.sh "$GOOD" 0
