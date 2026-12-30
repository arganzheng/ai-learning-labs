#!/usr/bin/env bash
# 编译并运行每个例子，输出与 expected.txt 比较；./run.sh --update 重写 expected.txt
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
mkdir -p build
for f in ex*.cpp; do
  name=${f%.cpp}
  echo "== $name"
  case $name in
    *_err)
      if $CXX -std=c++20 "$f" -o "build/$name" 2> "build/$name.log"; then echo "expected a compile error"; exit 1; fi
      echo "does not compile, as intended" ;;
    *)
      $CXX -std=c++20 -pthread "$f" -o "build/$name" 2> "build/$name.warn"
      # addresses differ from run to run: number them in the order they appear
      { "./build/$name" 2>/dev/null || echo "exit code $?"; } | awk '{
        while (match($0, /0x[0-9a-f][0-9a-f][0-9a-f]+/)) { a = substr($0, RSTART, RLENGTH)
          if (!(a in id)) id[a] = "@" ++n
          $0 = substr($0, 1, RSTART - 1) id[a] substr($0, RSTART + RLENGTH) } print }' ;;
  esac
done > build/out.txt
for f in build/ex*_err.log; do [ -f "$f" ] || continue; echo "--- $f"; cat "$f"; done
if [ "${1:-}" = "--update" ]; then cp build/out.txt expected.txt; fi
diff -u expected.txt build/out.txt
echo "all examples match expected.txt"


# the registrations run inside dlopen, before it returns
$CXX -std=c++20 -shared -fPIC plugin/plugin.cpp -o build/plugin.so
$CXX -std=c++20 plugin/main.cpp -o build/plugin_main -ldl
./build/plugin_main ./build/plugin.so | tee build/plugin.txt
diff build/plugin.txt <(printf 'main start\nregister add\nregister mul\ndlopen returned ok\n')

# initialization order across files follows the link order
for order in "registry ops" "ops registry"; do
  set -- $order
  $CXX -std=c++20 order/main.cpp order/$1.cpp order/$2.cpp -o build/order
  echo "$1.cpp $2.cpp -> $(./build/order)"
done | tee build/order.txt
grep -q 'function static: 2 ops' build/order.txt
[ "$(grep -c 'global: 0 ops' build/order.txt)" = 1 ]
