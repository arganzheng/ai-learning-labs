# 编译并运行两组测试
set -euo pipefail
cd "$(dirname "$0")"
b=${BUILD:-/tmp/minic10}/test
cmake -S . -B "$b" -DBUILD_TEST=ON > /dev/null
cmake --build "$b" -j 4 > /dev/null
ctest --test-dir "$b" --output-on-failure | grep -E "Passed|Failed|tests passed"
