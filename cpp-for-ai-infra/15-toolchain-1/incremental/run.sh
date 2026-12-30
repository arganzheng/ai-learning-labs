cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/inc; rm -rf $b; mkdir -p $b; cp *.cpp *.h CMakeLists.txt $b/; cd $b
export CCACHE_DIR=$PWD/ccache; ccache -M 1G > /dev/null; ccache --version | head -1; ninja --version; cmake --version | head -1
stats() { ccache --print-stats | grep -E '^(direct_cache_hit|preprocessed_cache_hit|cache_miss)\b' | tr '\t\n' '= '; ccache -z > /dev/null; echo; echo; }
build() { echo "\$ ninja -C build"; ninja -C build | sed 's/\r/\n/g' | grep -v "^ninja: Entering"; printf 'ccache: '; stats; }
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER_LAUNCHER=ccache > /dev/null
echo "=== 1. 第一次构建"; build
echo "=== 2. 什么都没改"; build
sleep 1; echo "=== 3. 改 version.cpp 的内容"; sed -i 's/0\.1/0.2/' version.cpp; echo "\$ ninja -C build -d explain -n | head"; ninja -C build -d explain -n 2>&1 | grep explain | head -3; build
sleep 1; echo "=== 4. 改 shape.h 里的函数"; sed -i 's/rows \* cols/cols * rows/' shape.h; build
sleep 1; echo "=== 5. 只在 shape.h 的行尾加注释"; sed -i 's/cols \* rows; }/cols * rows; }  \/\/ note/' shape.h; build
sleep 1; echo "=== 6. 在 shape.h 里加一行注释，行号变了"; sed -i '2a // another line' shape.h; build
sleep 1; echo "=== 7. 只碰一下时间戳"; touch shape.h; build
echo "=== 8. 删掉 build 重来"; rm -rf build; cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER_LAUNCHER=ccache > /dev/null; build
echo "=== 9. 开关固化在 CMakeCache.txt 里"
run cmake -S . -B build -DFAST_MATH=ON
run cmake -S . -B build
run grep FAST_MATH build/CMakeCache.txt
run cmake --fresh -S . -B build -G Ninja
echo "=== 10. 依赖从哪里来"
run ninja -C build
run ninja -C build -t deps CMakeFiles/ops.dir/add.cpp.o
