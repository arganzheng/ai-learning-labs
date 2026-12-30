cd "$(dirname "$0")"; . ../common.sh
b=../build/options; rm -rf $b; mkdir -p $b
g++ --version | head -1; clang++ --version | head -1; grep -m1 "model name" /proc/cpuinfo
echo "=== 1. 优化级别：指令条数和耗时"
for o in "-O0" "-O1" "-O2" "-O3" "-O3 -march=x86-64-v3"; do
  g++ $o -c axpy.cpp -o $b/axpy.o; g++ -O2 bench.cpp $b/axpy.o -o $b/bench
  echo "$o: $(objdump -d $b/axpy.o | grep -cE '^ +[0-9a-f]+:') instructions, $(./$b/bench)"
done
echo; echo "=== 2. 循环体：-O0 和 -O2"
g++ -O0 -c axpy.cpp -o $b/o0.o; run objdump -d --no-show-raw-insn -M intel $b/o0.o
g++ -O2 -c axpy.cpp -o $b/o2.o; run objdump -d --no-show-raw-insn -M intel $b/o2.o
echo "=== 3. -g 不改机器码，只让文件变大"
g++ -O2 -g -c axpy.cpp -o $b/o2g.o; g++ -O2 -c bench.cpp -o $b/bn.o; g++ -O2 -g -c bench.cpp -o $b/bg.o
for f in o2 o2g bn bg; do objcopy -O binary --only-section=.text $b/$f.o $b/$f.text; echo "$f.o: $(stat -c %s $b/$f.o) bytes, .text sha1 $(sha1sum < $b/$f.text | cut -c1-12)"; done
echo; echo "=== 4. 后出现的 -O 覆盖前面的"
g++ -O2 -O0 -c axpy.cpp -o $b/last.o; cmp $b/last.o $b/o0.o && echo "-O2 -O0 == -O0"
echo; echo "=== 5. NDEBUG"
g++ -O2 check.cpp -o $b/check && run ./$b/check
g++ -O2 -DNDEBUG check.cpp -o $b/check_n && run ./$b/check_n
echo "=== 6. 警告"
w="-Wreturn-type -Wnon-virtual-dtor -Wbool-operation -Wrange-loop-construct -Wformat"
run g++ -std=c++20 $w -c warnings.cpp -o /dev/null
run clang++ -std=c++20 $w -c warnings.cpp -o /dev/null
run g++ -std=c++20 -Werror=return-type -c warnings.cpp -o /dev/null
echo "=== 7. 按新 CPU 编，在旧 CPU 上跑（用 qemu 模拟一颗没有 AVX 的 CPU）"
g++ -O3 -march=x86-64-v3 -static axpy.cpp bench.cpp -o $b/avx2
run qemu-x86_64-static -cpu Nehalem ./$b/avx2
