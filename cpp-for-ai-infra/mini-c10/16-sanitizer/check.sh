# ASan 下：正常的 demo 没有报告，写错的程序一定报 heap-use-after-free
set -euo pipefail
cd "$(dirname "$0")"
b=${BUILD:-/tmp/minic10}/asan
cmake -S . -B "$b" -DUSE_ASAN=ON -DCMAKE_BUILD_TYPE=Debug > /dev/null
cmake --build "$b" -j 4 > /dev/null
"$b/demo"
if "$b/use_after_free" > "$b/report.txt" 2>&1; then echo "expected a crash"; exit 1; fi
grep -E "ERROR: AddressSanitizer: heap-use-after-free" "$b/report.txt" | sed 's/ on address.*//; s/==[0-9]*==//'
grep -A 3 -E "^(WRITE|freed by|previously allocated)" "$b/report.txt" | sed "s|$PWD/||; s/0x[0-9a-f]*/0x.../g"
