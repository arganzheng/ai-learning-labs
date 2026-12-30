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
      $CXX -std=c++20 "$f" -o "build/$name" 2> "build/$name.warn"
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


# what the preprocessor makes of the macros
$CXX -std=c++20 -E -P ex01_square.cpp | tail -4
$CXX -std=c++20 -E -P ex05_xmacro.cpp | tail -9

# one source file compiled twice, once per instruction set (x86 only)
# -march=x86-64: some distributions raise the default, which already defines __AVX2__
if [ "$(uname -m)" = x86_64 ]; then
  $CXX -std=c++20 -O2 -march=x86-64 -DCAPABILITY=DEFAULT -c capability/sum.cpp -o build/sum.DEFAULT.o
  $CXX -std=c++20 -O2 -march=x86-64 -mavx2 -DCAPABILITY=AVX2 -c capability/sum.cpp -o build/sum.AVX2.o
  $CXX -std=c++20 capability/main.cpp build/sum.DEFAULT.o build/sum.AVX2.o -o build/capability
  nm -C build/capability | grep 'sum('
  ./build/capability | tee build/capability.txt
  grep -q 'DEFAULT width=1 sum=55' build/capability.txt
fi
