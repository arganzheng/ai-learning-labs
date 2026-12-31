#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../H1/env.sh
export LC_ALL=C

pass=-tritongpu-remove-layout-conversions
filecheck="$LLVM_BIN/FileCheck"
test -x "$filecheck"
test -x "$GOOD"
test -x "$BAD"

capture() {
    local stem=$1 status=0
    shift
    "$@" >"$stem.stdout.mlir" 2>"$stem.stderr.txt" || status=$?
    printf '%s\n' "$status" >"$stem.exit.txt"
}

for variant in good bad; do
    binary=$GOOD
    [[ $variant == good ]] || binary=$BAD
    "$binary" --version >"$variant.version.stdout.txt" 2>"$variant.version.stderr.txt"
    capture "$variant.after" "$binary" remsi-fixture.mlir "$pass"
    mv -- "$variant.after.stdout.mlir" "$variant.after.mlir"
    test "$( <"$variant.after.exit.txt" )" -eq 0
done

for suffix in mlir stderr.txt exit.txt; do
    cp -- "bad.after.$suffix" "bad.direct-after.$suffix"
done
printf 'direct\n' >bad.after.selection.txt

scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
printf 'input\tsetting\tbinary\trun\tpass_exit\tfilecheck_exit\tbroadcasts\tstdout_sha256\n' >runs.tsv
printf 'input\tsetting\tbinary\twrong_ir\tpass_errors\ttotal\n' >summary.tsv
for fixture in remsi lit; do
    input=remsi-fixture.mlir
    [[ $fixture == remsi ]] || input=../H1/regression.mlir
    for setting in default disable-threading print-before-all; do
        flags=()
        case "$setting" in
            disable-threading) flags=(--mlir-disable-threading) ;;
            print-before-all) flags=(--mlir-print-ir-before-all) ;;
        esac
        for variant in good bad; do
            binary=$GOOD
            [[ $variant == good ]] || binary=$BAD
            wrong=0 errors=0
            for run in {01..20}; do
                stem="$scratch/$fixture/$setting/$variant/$run"
                mkdir -p -- "$(dirname -- "$stem")"
                capture "$stem" "$binary" "$input" "$pass" "${flags[@]}"
                pass_status=$(<"$stem.exit.txt")
                check_status=NA broadcasts=NA
                if [[ $pass_status != 0 ]]; then
                    errors=$((errors + 1))
                else
                    check_status=0
                    "$filecheck" "$input" <"$stem.stdout.mlir" \
                        >"$stem.filecheck.stdout.txt" 2>"$stem.filecheck.stderr.txt" || check_status=$?
                    test "$check_status" -le 1
                    broadcasts=$(awk '/ = tt.broadcast / { ++n } END { print n+0 }' "$stem.stdout.mlir")
                    if [[ $check_status == 1 ]]; then
                        wrong=$((wrong + 1))
                        if [[ $fixture == remsi && $variant == bad && ! -e $scratch/selected ]]; then
                            cp -- "$stem.stdout.mlir" bad.after.mlir
                            cp -- "$stem.stderr.txt" bad.after.stderr.txt
                            cp -- "$stem.exit.txt" bad.after.exit.txt
                            printf '%s\n' "$fixture/$setting/$variant/$run" >bad.after.selection.txt
                            touch -- "$scratch/selected"
                        fi
                    fi
                fi
                hash=$(sha256sum "$stem.stdout.mlir")
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                    "$fixture" "$setting" "$variant" "$run" "$pass_status" \
                    "$check_status" "$broadcasts" "${hash%% *}" >>runs.tsv
            done
            printf '%s\t%s\t%s\t%s\t%s\t20\n' \
                "$fixture" "$setting" "$variant" "$wrong" "$errors" >>summary.tsv
        done
    done
done
tar --sort=name --mtime=@0 --owner=0 --group=0 -C "$scratch" -czf runs.tar.gz remsi lit
status=0
diff -u good.after.mlir bad.after.mlir >after.diff 2>diff.stderr.txt || status=$?
printf '%s\n' "$status" >diff.exit.txt
test "$status" -le 1
cat summary.tsv
