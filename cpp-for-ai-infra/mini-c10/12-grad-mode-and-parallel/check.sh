# 用 ThreadSanitizer 再跑一遍：引用计数和 parallel_for 都没有数据竞争
set -euo pipefail
cd "$(dirname "$0")"
bin=${BUILD:-/tmp}/demo-tsan
${CXX:-c++} -std=c++20 -g -O1 -fsanitize=thread -I. examples/demo.cpp $(find minic10 -name '*.cpp') -pthread -o "$bin"
"$bin" | diff expected.txt -
echo "ThreadSanitizer: no data race"
