cd "$(dirname "$0")"; . ../common.sh
b=../build/find-torch-build; rm -rf $b
echo "=== 1. 不告诉 CMake torch 在哪里"
run cmake -S . -B $b -G Ninja
echo "=== 2. 问 Python 要路径"
prefix=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
echo "torch.utils.cmake_prefix_path = $prefix"
ls "$prefix" "$prefix/Torch" "$prefix/Caffe2"
rm -rf $b
run cmake -S . -B $b -G Ninja -DCMAKE_PREFIX_PATH="$prefix" -DSHOW=ON
run cmake --build $b -- -v
run ./$b/hello
echo "=== 3. 不设 CMAKE_CXX_STANDARD，编译命令里有没有 -std"
sed '/CMAKE_CXX_STANDARD/d' CMakeLists.txt > ../build/nostd.txt
mkdir -p ../build/nostd; cp ../build/nostd.txt ../build/nostd/CMakeLists.txt; cp main.cpp ../build/nostd/
cmake -S ../build/nostd -B ../build/nostd/b -G Ninja -DCMAKE_PREFIX_PATH="$prefix" > /dev/null 2>&1
grep -o '\-std=[a-z0-9+]*' ../build/nostd/b/compile_commands.json || echo "no -std in the command"
