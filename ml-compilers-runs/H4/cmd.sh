#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../H1/env.sh
input=$(realpath ../H1/regression.mlir)
pass=-tritongpu-remove-layout-conversions

probe() {
    local k=$1 status=0 verdict
    local stem="k-$k"
    if [[ "$k" -eq 0 ]]; then
        # Zero-pass bad prefix: keep the actual fixture bytes.
        cp -- "$input" "$stem.bad-prefix.mlir"
        "$GOOD" "$stem.bad-prefix.mlir" "$pass" >"$stem.good-finish.mlir" 2>"$stem.good.stderr.txt"
    else
        "$BAD" "$input" "$pass" >"$stem.bad-prefix.mlir" 2>"$stem.bad.stderr.txt"
        # At the last boundary there are no passes left; the good binary parses and verifies.
        "$GOOD" "$stem.bad-prefix.mlir" >"$stem.good-finish.mlir" 2>"$stem.good.stderr.txt"
    fi
    "$LLVM_BIN/FileCheck" "$input" <"$stem.good-finish.mlir" \
        >"$stem.filecheck.stdout.txt" 2>"$stem.filecheck.stderr.txt" || status=$?
    printf '%s\n' "$status" >"$stem.filecheck.exit.txt"
    case "$status" in
        0) verdict=PASS ;;
        1) verdict=FAIL ;;
        *) return "$status" ;;
    esac
    printf '%s\t%s\n' "$k" "$verdict"
}

{
    printf 'k\tFileCheck\n'
    probe 0
    probe 1
    test "$(cat k-0.filecheck.exit.txt)" -eq 0
    test "$(cat k-1.filecheck.exit.txt)" -eq 1
    printf 'First failing pass: 1, %s\n' "$pass"
} >bisect.stdout.txt 2>bisect.stderr.txt
