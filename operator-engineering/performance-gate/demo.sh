#!/bin/bash
# 用正文里的示意数据跑一遍 perf_gate.py（不需要 GPU）
PY=${PY:-python3}; HERE=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; cd "$T"
mk() { local n=$1 i=0; shift; for v in "$@"; do i=$((i+1)); echo "{\"avg_latency\": $v}" > "$n$i.json"; done; }
mk base 2.10 2.12 2.08 2.11 2.09
mk a 2.20 2.18 2.22 2.19 2.21
mk b 2.12 2.08 2.13 2.09 2.13
mk fast 2.00 1.99 2.01
run() { echo "\$ perf_gate.py $*"; $PY "$HERE/perf_gate.py" "$@"; echo "退出码 $?"; }
run record baseline.json H100 abc1234 alice base1.json base2.json base3.json base4.json base5.json
run check baseline.json H100 a1.json a2.json a3.json a4.json a5.json
run check baseline.json H100 b1.json b2.json b3.json b4.json b5.json
run check baseline.json H100 fast1.json fast2.json fast3.json
run check baseline.json H200 b1.json
