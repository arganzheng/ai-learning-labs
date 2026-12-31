#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../H1/env.sh
input=$(realpath ../H1/regression.mlir)
for variant in good bad; do
    binary=$GOOD
    [[ "$variant" == good ]] || binary=$BAD
    testdir=../H1
    [[ "$variant" == good ]] || testdir=../H2
    cp -- "$testdir/run.stdout.mlir" "$variant.after.mlir"
    "$binary" "$input" -tritongpu-remove-layout-conversions \
        >"$variant.replay-after.mlir" 2>"$variant.after.stderr.txt"
    "$binary" "$input" --mlir-disable-threading \
        -tritongpu-remove-layout-conversions --mlir-print-ir-before-all --mlir-print-ir-after-all \
        >"$variant.instrumented-after.mlir" 2>"$variant.dump.stderr.txt"
    awk '/IR Dump Before/{on=1;next} /IR Dump After/{on=0} on' "$variant.dump.stderr.txt" \
        >"$variant.before.mlir" 2>"$variant.extract.stderr.txt"
done
cmp good.before.mlir bad.before.mlir >compare.stdout.txt 2>compare.stderr.txt
status=0
diff -u good.after.mlir bad.after.mlir >after.diff 2>diff.stderr.txt || status=$?
test "$status" -eq 1
