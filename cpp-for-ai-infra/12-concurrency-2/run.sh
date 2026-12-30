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
      { "./build/$name" 2>"build/$name.err" || echo "exit code $?"; } | awk '{
        while (match($0, /0x[0-9a-f][0-9a-f][0-9a-f]+/)) { a = substr($0, RSTART, RLENGTH)
          if (!(a in id)) id[a] = "@" ++n
          $0 = substr($0, 1, RSTART - 1) id[a] substr($0, RSTART + RLENGTH) } print }' ;;
  esac
done > build/out.txt
for f in build/ex*_err.log; do [ -f "$f" ] || continue; echo "--- $f"; cat "$f"; done
if [ "${1:-}" = "--update" ]; then cp build/out.txt expected.txt; fi
diff -u expected.txt build/out.txt
echo "all examples match expected.txt"



# race.cpp：结果每次不同，只确认它会丢数
$CXX -std=c++20 -pthread race.cpp -o build/race
for i in 1 2 3 4 5; do ./build/race; done | tee build/race.txt

# ThreadSanitizer：哪些写法有数据竞争
tsan() {   # tsan <文件> <race|clean> [编译选项...]
  local src=$1 want=$2; shift 2
  $CXX -std=c++20 -g -O1 -fsanitize=thread -pthread "$@" "$src" -o build/tsan
  local got=clean
  for i in 1 2 3 4 5 6 7 8 9 10; do
    ./build/tsan > /dev/null 2> build/tsan.log || true
    if grep -q "WARNING: ThreadSanitizer: data race" build/tsan.log; then got=race; break; fi
  done
  echo "$src $*: $got"
  [ $got = "$want" ] || { cat build/tsan.log; exit 1; }
}
tsan race.cpp race; cp build/tsan.log build/race.tsan.log
tsan ex01_mutex.cpp clean
tsan ex04_queue.cpp clean
tsan message.cpp clean
tsan message.cpp race -DWRITE=std::memory_order_relaxed -DREAD=std::memory_order_relaxed
tsan refcount.cpp clean
tsan refcount.cpp race -DORDER=std::memory_order_relaxed

# Apple clang 不带 OpenMP；g++ 直接支持，clang++ 需要 libomp
if $CXX -std=c++20 -fopenmp openmp.cpp -o build/openmp 2> /dev/null; then
  ./build/openmp | tee build/openmp.txt
  diff <(sort build/openmp.txt) <(printf 'thread %d of 4\n' 0 1 2 3)
else
  echo "openmp.cpp skipped: $CXX has no OpenMP"
fi
