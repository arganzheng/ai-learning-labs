#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../H1/env.sh
test -x "$GOOD"
source_file=lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp
patch="$(realpath ../H1/pr-10646.patch)"
ninja=$(sed -n 's/^CMAKE_MAKE_PROGRAM:FILEPATH=//p' "$TRITON_BUILD/CMakeCache.txt")
test -x "$ninja"
git -C "$TRITON_SRC" diff --quiet HEAD -- "$source_file"
git -C "$TRITON_SRC" apply --reverse --check --include="$source_file" "$patch"
git -C "$TRITON_SRC" apply --reverse --include="$source_file" "$patch"
restore() {
    git -C "$TRITON_SRC" apply --include="$source_file" "$patch" &&
        cp -p -- "$GOOD" "$TRITON_BUILD/bin/triton-opt"
}
trap restore EXIT
git -C "$TRITON_SRC" diff HEAD -- "$source_file" >source-only.diff 2>source-diff.stderr.txt
/usr/bin/time -f 'Elapsed: %e seconds' -o incremental-wall.txt \
    "$ninja" -C "$TRITON_BUILD" -j "$(nproc)" triton-opt >build.stdout.txt 2>build.stderr.txt
cp -p -- "$TRITON_BUILD/bin/triton-opt" "$BAD"
{
    printf 'Incremental build directory (du -sh and du -sB1):\n'
    du -sh "$TRITON_BUILD"
    du -sB1 "$TRITON_BUILD"
    printf 'CPU cores: '
    nproc
    free -h
} >incremental-stats.txt 2>stats.stderr.txt
export LLVM_BIN H_BUILDS TRITON_BUILD TRITON_PYTHON
bash ../H1/run-test.sh "$BAD" 1
restore
trap - EXIT
git -C "$TRITON_SRC" diff --quiet HEAD -- "$source_file"
