cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/python; rm -rf $b; mkdir -p $b
prefix=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)'); py=$(command -v python)
g="gdb -q -batch -ex set\ breakpoint\ pending\ on"
G() { gdb -q -batch -ex 'set breakpoint pending on' -ex 'set print thread-events off' "$@" 2>&1 | grep -vE '^\[(New|Thread|Inferior)|^Using host|debuginfod|^Enable|separate debug'; }
echo "=== 1. PyTorch 的 wheel：断在 mul_kernel"
G -ex 'rbreak mul_kernel' -ex 'info breakpoints' -ex 'break THPVariable_mul' -ex run -ex 'info breakpoints' -ex bt --args $py -c "import torch; print(torch.ones(2) * 3)" | cut -c1-400 | head -60
echo "--- import 之后再用正则断"
G -ex 'break THPVariable_mul' -ex run -ex 'rbreak mul_kernel' -ex continue -ex bt --args $py -c "import torch; a=torch.ones(2); print(torch.mul(a, a))" | cut -c1-300 | head -80
nm -C $(dirname $prefix)/../lib/libtorch_cpu.so 2>&1 | grep -E "mul_kernel" | head; nm -DC $(dirname $prefix)/../lib/libtorch_cpu.so | grep -cE " T at::"
echo "=== 2. 自己的扩展（-g）"
cmake -S . -B $b/dbg -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Debug > /dev/null 2>&1; cmake --build $b/dbg | tail -2
so=$b/dbg/libscale.so
run python use.py $so
curl -sSfL https://raw.githubusercontent.com/pytorch/pytorch/v2.14.0/tools/gdb/pytorch-gdb.py -o $b/pytorch-gdb.py
G -ex 'break scale' -ex run -ex next -ex next -ex next -ex 'info args' -ex 'p self' -ex 'p sizes' -ex 'p keys' -ex "source $b/pytorch-gdb.py" -ex 'torch-tensor-repr self' -ex 'torch-int-array-ref-repr sizes' -ex 'torch-dispatch-keyset-repr keys' -ex bt --args $py use.py $so | cut -c1-300
echo "=== 3. 报错带 C++ 栈"
echo "import sys, torch; torch.ops.load_library(sys.argv[1]); torch.ops.myops.scale(torch.tensor(1.0), 2.0)" > $b/bad.py
run python $b/bad.py $so
TORCH_SHOW_CPP_STACKTRACES=1 python $b/bad.py $so 2>&1 | cut -c1-260 | head -50 || true
echo "=== 4. 插桩过的 .so 装进没有插桩的 python"
m=../../mini-c10/17-tests
cmake -S $m -B $b/asan -DCMAKE_BUILD_TYPE=Debug -DUSE_ASAN=ON -DBUILD_PYTHON=ON -DCMAKE_CXX_COMPILER=g++ -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPython_EXECUTABLE=$py > /dev/null; cmake --build $b/asan -j 4 > /dev/null
export PYTHONPATH=$b/asan
run python $m/examples/demo.py
LD_PRELOAD=$(g++ -print-file-name=libasan.so) python $m/examples/demo.py 2>&1 | head -20 || true
echo "--- detect_leaks=0"
ASAN_OPTIONS=detect_leaks=0 LD_PRELOAD=$(g++ -print-file-name=libasan.so) python $m/examples/demo.py
