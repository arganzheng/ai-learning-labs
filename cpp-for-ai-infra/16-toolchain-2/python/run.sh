cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/python; rm -rf $b; mkdir -p $b
prefix=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)'); py=$(command -v python)
G() { gdb -q -batch -ex 'set breakpoint pending on' -ex 'set print thread-events off' "$@" 2>&1 | grep -vE '^\[(New|Thread|Inferior)|^Using host|debuginfod|^Enable|separate debug' || true; }
echo "=== 1. PyTorch 的 wheel：断在 mul_kernel"
# 停在 import 完之后的第一个乘法入口，这时 libtorch_cpu.so 已经加载；Python 的帧是 C 代码，要先把语言切成 C++
G -ex 'break THPVariable_mul' -ex run -ex 'set language c++' -ex 'break mul_kernel' -ex 'info breakpoints' -ex continue -ex bt -ex 'info args' --args $py -c "import torch; print(torch.ones(2) * 3)" | cut -c1-400 | sed -n 1,80p
echo "--- libtorch_cpu.so 里的 mul_kernel"
nm -C $(dirname $prefix)/../lib/libtorch_cpu.so > $b/nm.txt 2>&1 || true
grep -E "::mul_kernel\(at::TensorIteratorBase&\)$" $b/nm.txt || true
echo "=== 2. 自己的扩展（-g）"
cmake -S . -B $b/dbg -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Debug > /dev/null 2>&1; cmake --build $b/dbg | tail -2
so=$b/dbg/libscale.so
run python use.py $so
curl -sSfL https://raw.githubusercontent.com/pytorch/pytorch/v2.14.0/tools/gdb/pytorch-gdb.py -o $b/pytorch-gdb.py
G -ex 'break scale' -ex run -ex next -ex next -ex next -ex 'info args' -ex 'p self' -ex 'p sizes' -ex 'p keys' -ex "source $b/pytorch-gdb.py" -ex 'torch-tensor-repr self' -ex 'torch-int-array-ref-repr sizes' -ex 'torch-dispatch-keyset-repr keys' -ex bt --args $py use.py $so | cut -c1-300
echo "=== 3. 报错带 C++ 栈"
echo "import sys, torch; torch.ops.load_library(sys.argv[1]); torch.ops.myops.scale(torch.tensor(1.0), 2.0)" > $b/bad.py
run python $b/bad.py $so
TORCH_SHOW_CPP_STACKTRACES=1 python $b/bad.py $so 2>&1 | cut -c1-260 | sed -n 1,50p || true
echo "=== 4. 插桩过的 .so 装进没有插桩的 python"
m=../../mini-c10/17-tests
cmake -S $m -B $b/asan -DCMAKE_BUILD_TYPE=Debug -DUSE_ASAN=ON -DBUILD_PYTHON=ON -DCMAKE_CXX_COMPILER=g++ -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPython_EXECUTABLE=$py > /dev/null; cmake --build $b/asan -j 4 > /dev/null
export PYTHONPATH=$b/asan
run python $m/examples/demo.py
asan=$(g++ -print-file-name=libasan.so); stdcxx=$(g++ -print-file-name=libstdc++.so)
echo "--- 只预加载 libasan：python 没有链接 libstdc++，抛异常时出错"
ASAN_OPTIONS=detect_leaks=0 LD_PRELOAD="$asan" python $m/examples/demo.py 2>&1 | sed -n 1,8p || true
echo "--- 两个都预加载"
ASAN_OPTIONS=detect_leaks=0 LD_PRELOAD="$asan $stdcxx" python $m/examples/demo.py
echo "--- 不关泄漏检测"
LD_PRELOAD="$asan $stdcxx" python $m/examples/demo.py > $b/leak.txt 2>&1 || true
sed -n 1,14p $b/leak.txt; tail -2 $b/leak.txt
