#!/usr/bin/env bash
# 编译每个模块，再运行 run_*.py，输出与 expected.txt 比较；./run.sh --update 重写 expected.txt
# PYTHON 要带头文件，并装了 pybind11
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
PYTHON=${PYTHON:-python3}
mkdir -p build
SUFFIX=$($PYTHON -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
INC="-I$($PYTHON -c "import sysconfig; print(sysconfig.get_path('include'))")"
PYBIND="-I$($PYTHON -c "import pybind11; print(pybind11.get_include())")"
LD=""; [ "$(uname)" = Darwin ] && LD="-undefined dynamic_lookup"   # macOS：解释器里的符号留到加载时再找
build() { $CXX -std=c++20 -O1 -fPIC -shared -fvisibility=hidden $INC $PYBIND $LD "$1.cpp" -o "build/${2:-$1}$SUFFIX"; }
for m in demo demo2 refs convert gil; do build $m; done
cp "build/demo$SUFFIX" "build/wrong_name$SUFFIX"                  # 文件名和 PyInit_ 后面的名字不一致
for m in demo refs convert gil; do
  echo "== run_$m.py"
  PYTHONPATH=build $PYTHON run_$m.py 2> build/$m.err
done | sed "s#(build/[^)]*)##; s#(/[^)]*)##" > build/out.txt
cat build/gil.err
if [ "${1:-}" = "--update" ]; then cp build/out.txt expected.txt; fi
diff -u expected.txt build/out.txt
echo "all examples match expected.txt"
