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
      $CXX -std=c++20 -Wall -Wextra "$f" -o "build/$name"
      "./build/$name" || echo "exit code $?" ;;
  esac
done > build/out.txt
for f in build/ex*_err.log; do echo "--- $f"; cat "$f"; done
if [ "${1:-}" = "--update" ]; then cp build/out.txt expected.txt; fi
diff -u expected.txt build/out.txt
echo "all examples match expected.txt"
