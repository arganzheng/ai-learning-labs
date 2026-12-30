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

# a template defined in a .cpp: each file compiles, the link fails
if $CXX -std=c++20 undefined/twice.cpp undefined/main.cpp -o build/undefined 2> build/undefined.log; then echo "expected a link error"; exit 1; fi
grep -i 'undefined' build/undefined.log
# a long template error: the last frame is the line in our own file
grep -E 'ex12_long_error_err.cpp:6:.*(requested here|required from here)' build/ex12_long_error_err.log
# one copy of the code per type
nm -C build/ex06_handwritten | grep 'scale<'
