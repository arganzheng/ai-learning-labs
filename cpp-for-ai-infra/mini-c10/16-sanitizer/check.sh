# 不开 ASan：写错的程序不报错，读到别人的数据。开了 ASan：正常的程序没有报告，写错的一定报
set -euo pipefail
cd "$(dirname "$0")"
b=${BUILD:-/tmp/minic10}/asan
plain=${BUILD:-/tmp/minic10}/plain
cmake -S . -B "$plain" -DCMAKE_BUILD_TYPE=Debug > /dev/null
cmake --build "$plain" -j 4 > /dev/null
echo "--- without ASan"
"$plain/use_after_free"
"$plain/keep_alive" | tee "$plain/out.txt"; grep -qx "p\[0\] = 1" "$plain/out.txt"
echo "--- with ASan"
cmake -S . -B "$b" -DUSE_ASAN=ON -DCMAKE_BUILD_TYPE=Debug > /dev/null
cmake --build "$b" -j 4 > /dev/null
"$b/demo"
"$b/keep_alive"
if "$b/use_after_free" > "$b/report.txt" 2>&1; then echo "expected a crash"; exit 1; fi
sed "s|$PWD/||g; s|$b/||g; /^Shadow byte legend/,\$d" "$b/report.txt"
grep -q "ERROR: AddressSanitizer: heap-use-after-free" "$b/report.txt"
grep -q "READ of size 4" "$b/report.txt"
grep -q "in main .*use_after_free.cpp:18" "$b/report.txt"
grep -q "minic10::DataPtr::~DataPtr" "$b/report.txt"
