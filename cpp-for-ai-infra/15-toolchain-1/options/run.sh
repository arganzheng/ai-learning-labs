cd "$(dirname "$0")"; . ../common.sh
b=../build/options; rm -rf $b; mkdir -p $b
g++ --version | head -1; clang++ --version | head -1; grep -m1 "model name" /proc/cpuinfo
echo "=== 1. 优化级别：指令条数和耗时"
# 有的发行版改过 gcc 默认的 -march，这里都写明
M="-march=x86-64"; echo "default: $(g++ -Q --help=target | grep -m1 -- '-march=')"
for o in "-O0 $M" "-O1 $M" "-O2 $M" "-O3 $M" "-O3 -march=x86-64-v3" "-Og $M"; do
  g++ $o -c axpy.cpp -o $b/axpy.o; g++ -O2 $M bench.cpp $b/axpy.o -o $b/bench
  best=$(for i in 1 2 3 4 5 6 7; do ./$b/bench; done | sort -n | head -1)
  echo "$o: $(objdump -d $b/axpy.o | grep -cE '^ +[0-9a-f]+:') instructions, $(size $b/axpy.o | awk 'NR==2{print $1}') bytes, best of 7: $best"
done
echo; echo "=== 2. 循环体：-O0 和 -O2"
g++ -O0 $M -c axpy.cpp -o $b/o0.o; run objdump -d --no-show-raw-insn -M intel $b/o0.o
g++ -O2 $M -c axpy.cpp -o $b/o2.o; run objdump -d --no-show-raw-insn -M intel $b/o2.o
echo "=== 3. -g 不改机器码，只让文件变大"
g++ -O2 $M -g -c axpy.cpp -o $b/o2g.o
for f in o2 o2g; do objcopy -O binary --only-section=.text $b/$f.o $b/$f.text; echo "$f.o: $(stat -c %s $b/$f.o) bytes, .text sha1 $(sha1sum < $b/$f.text | cut -c1-12)"; done
echo; echo "=== 4. 后出现的 -O 覆盖前面的"
g++ -O2 -O0 $M -c axpy.cpp -o $b/last.o; cmp $b/last.o $b/o0.o && echo "-O2 -O0 == -O0"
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
run qemu-x86_64 -cpu Nehalem ./$b/avx2
run ./$b/avx2
objdump -d --no-show-raw-insn -M intel $b/avx2 | grep -A60 '<_Z4axpyfPKfPfi>:' | grep -m3 ymm
