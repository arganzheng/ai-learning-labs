cd "$(dirname "$0")"; . ../common.sh
b=../build/debugger; rm -rf $b; mkdir -p $b
g++ -g -O0 total.cpp -o $b/total; run ./$b/total
echo "=== 1. gdb"; run gdb -q -batch -x session.gdb ./$b/total
echo "=== 2. lldb"; clang++ -g -O0 total.cpp -o $b/total_clang
run lldb --no-use-colors -b -s session.lldb ./$b/total_clang
echo "=== 3. 没有 -g"; g++ -O0 total.cpp -o $b/total_nog
run gdb -q -batch -ex 'break total' -ex run -ex bt -ex 'info args' -ex 'info locals' ./$b/total_nog
echo "=== 4. -O2 -g"; g++ -g -O2 total.cpp -o $b/total_o2
run gdb -q -batch -ex 'break total' -ex run -ex bt -ex 'info args' -ex 'info locals' -ex next -ex 'info locals' ./$b/total_o2
echo "=== 5. mini-c10 的 add_cpu：Debug 和 RelWithDebInfo"
m=../../mini-c10/17-tests
for t in Debug RelWithDebInfo; do
  cmake -S $m -B $b/$t -DCMAKE_BUILD_TYPE=$t > /dev/null; cmake --build $b/$t -j 4 > /dev/null
  echo "--- $t"
  run gdb -q -batch -ex 'set breakpoint pending on' -ex 'break add_cpu' -ex run -ex bt -ex 'info args' -ex next -ex next -ex next -ex 'info locals' -ex 'print a.sizes()' -ex 'print a.use_count()' -ex 'print a.data_ptr<float>()[1]' ./$b/$t/demo
  nm -C $b/$t/libminic10.so | grep -c "add_cpu" | sed 's/^/symbols with add_cpu: /'
done
run gdb -q -batch -ex 'set breakpoint pending on' -ex 'break add.cpp:22' -ex run -ex bt -ex 'info args' -ex 'info locals' -ex 'print pa[1]' -ex finish ./$b/Debug/demo
echo "=== 6. 一个变量在哪几条指令里有值（-O2 -g）"
run readelf --debug-dump=info $b/total_o2
run readelf --debug-dump=loc $b/total_o2
run objdump -d --no-show-raw-insn -M intel $b/total_o2 --disassemble=_Z5totalPKfi
echo "=== 7. watch"
run gdb -q -batch -ex 'break total' -ex run -ex 'watch s' -ex continue -ex continue ./$b/total
