#!/usr/bin/env bash
# 逐步编译并运行 mini-c10，输出与每一步的 expected.txt 逐字比较。
#   ./run.sh              全部
#   ./run.sh 05           只跑 05-*
#   ./run.sh --update 05  重写 expected.txt
# 13 起需要 pybind11：pip install pybind11；换解释器用 PYTHON=...
set -euo pipefail
PYTHON=${PYTHON:-python3}
cd "$(dirname "$0")"
update=0
if [ "${1:-}" = "--update" ]; then update=1; shift; fi
for dir in ${1:-}*/; do
  dir=${dir%/}
  [ -f "$dir/CMakeLists.txt" ] || continue
  echo "== $dir"
  args=()
  if [ -d "$dir/python" ]; then
    args=(-DBUILD_PYTHON=ON -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" -DPython_EXECUTABLE="$(command -v "$PYTHON")")
  fi
  cmake -S "$dir" -B "build/$dir" ${args[@]+"${args[@]}"} > "build-$$.log" 2>&1 || { cat "build-$$.log"; rm "build-$$.log"; exit 1; }
  rm "build-$$.log"
  cmake --build "build/$dir" -j 4 > "build/$dir/build.log" 2>&1 || { cat "build/$dir/build.log"; exit 1; }
  if grep -n "warning:.*\[-W" "build/$dir/build.log"; then exit 1; fi
  {
    if [ -x "build/$dir/demo" ]; then "./build/$dir/demo"; fi
    if [ -f "$dir/examples/demo.py" ]; then PYTHONPATH="build/$dir" "$PYTHON" "$dir/examples/demo.py"; fi
  } | sed "s|$PWD/$dir/||" > "build/$dir/out.txt"   # 去掉绝对路径
  if [ $update = 1 ]; then cp "build/$dir/out.txt" "$dir/expected.txt"; fi
  # 宏调用跨多行时，__LINE__ 在 g++ 上是第一行，在 clang 上是最后一行，所以比较时忽略行号
  norm() { sed -E 's/(\.(cpp|h)):[0-9]+/\1:LINE/' "$1"; }
  diff -u <(norm "$dir/expected.txt") <(norm "build/$dir/out.txt")
  if [ -f "$dir/check.sh" ]; then BUILD="$PWD/build/$dir" bash "$dir/check.sh"; fi
done
echo "all steps passed"
