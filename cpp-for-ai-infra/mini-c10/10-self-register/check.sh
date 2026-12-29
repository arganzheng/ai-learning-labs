# 四种链接方式：注册代码什么时候会丢。由 ../run.sh 调用，也可以单独运行：bash check.sh
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
out=${BUILD:-/tmp/minic10-link}/link; rm -rf "$out"; mkdir -p "$out"
srcs=$(find minic10 -name '*.cpp' | sort)
for f in $srcs; do
  $CXX -std=c++20 -fPIC -fvisibility=hidden -I. -c "$f" -o "$out/$(basename "$f" .cpp).o"
done
$CXX -std=c++20 -I. -c examples/demo.cpp -o "$out/main.obj"
cd "$out"
first() { "$1" | grep -E 'registered|unknown' | head -2; }

echo "A. link the object files directly"
$CXX main.obj ./*.o -o a && first ./a
echo "B. static library"
rm -f libminic10.a && ar rcs libminic10.a ./*.o
$CXX main.obj libminic10.a -o b && first ./b
echo "C. static library, keep every object file"
if [ "$(uname)" = Darwin ]; then
  $CXX main.obj -Wl,-force_load,libminic10.a -o c
else
  $CXX main.obj -Wl,--whole-archive libminic10.a -Wl,--no-whole-archive -o c
fi
first ./c
echo "D. shared library"
$CXX -shared ./*.o -o libminic10.so
$CXX main.obj ./libminic10.so -Wl,-rpath,. -o d && first ./d

# 结论写死在这里，变了就失败
./b | grep -q "0 operators" && ./b | grep -q "unknown operator add"
for p in a c d; do "./$p" | grep -q "2 operators"; done
