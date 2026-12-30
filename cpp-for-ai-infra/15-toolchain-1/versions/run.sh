cd "$(dirname "$0")"; . ../common.sh
b=../build/versions; mkdir -p $b
for i in debian:12-slim gcc:8 gcc:11 gcc:14; do docker pull -q $i > /dev/null; done
echo "=== 1. 用 C++17 编 PyTorch 的头文件"
inc=$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include"))')
echo "\$ g++ -std=c++17 -I\$TORCH/include -I\$TORCH/include/torch/csrc/api/include -c old_std.cpp"
g++ -std=c++17 -I$inc -I$inc/torch/csrc/api/include -c old_std.cpp -o /dev/null > $b/std17.log 2>&1 || true
sed "s|$inc|\$TORCH/include|g" $b/std17.log | grep -E "error" | head -5; echo "errors: $(grep -c 'error' $b/std17.log)"; echo
echo "=== 2. 新机器上编，旧系统上跑"
g++ -std=c++20 hello.cpp -o $b/hello; run ./$b/hello
objdump -T $b/hello | grep -oE "GLIBCXX_[0-9.]+" | sort -Vu | tail -3
run docker run --rm -v "$PWD/$b:/w" debian:12-slim /w/hello
run docker run --rm -v "$PWD/$b:/w" gcc:11 /w/hello
for i in gcc:11 gcc:14; do echo "$i: $(docker run --rm $i sh -c 'strings /usr/local/lib64/libstdc++.so.6 | grep -E "^GLIBCXX_3" | sort -V | tail -1')"; done
echo "=== 3. torch 的 wheel 要求哪个版本的 glibc 和 libstdc++"
lib=$(dirname $inc)/lib/libtorch_cpu.so
objdump -T $lib | grep -oE '(GLIBC|GLIBCXX|CXXABI)_[0-9.]+' | sort -Vu | awk -F_ '{last[$1]=$0} END {for (k in last) print last[k]}'
readelf -p .comment $lib | head -8
python -c 'import torch; print(torch.__config__.show())'
echo "=== 4. 编译器太旧"
run docker run --rm -v "$PWD:/w" gcc:8 g++ -std=c++20 -c /w/hello.cpp -o /dev/null
