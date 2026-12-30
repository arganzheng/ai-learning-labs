cd "$(dirname "$0")"; . ../common.sh
b=../build/debugger; rm -rf $b; mkdir -p $b
g++ -g -O0 total.cpp -o $b/total; run ./$b/total
echo "=== 1. gdb"; run gdb -q -batch -x session.gdb ./$b/total
echo "=== 2. lldb"; clang++ -g -O0 total.cpp -o $b/total_clang
run lldb --no-use-colors -b -s session.lldb ./$b/total_clang
echo "=== 3. 没有 -g"; g++ -O0 total.cpp -o $b/total_nog
run gdb -q -batch -ex 'break total' -ex run -ex bt -ex 'info args' -ex 'info locals' ./$b/total_nog
echo "=== 4. -O2 -g"; g++ -g -O2 -march=x86-64 total.cpp -o $b/total_o2
run gdb -q -batch -ex 'break total' -ex run -ex bt -ex 'info args' -ex 'info locals' -ex next -ex 'info locals' ./$b/total_o2
echo "--- 不许内联，再看变量"
g++ -g -O2 -march=x86-64 -fno-inline total.cpp -o $b/total_ni
run gdb -q -batch -ex 'break total' -ex run -ex bt -ex 'info args' -ex 'info locals' -ex next -ex next -ex next -ex 'info args' -ex 'info locals' -ex finish ./$b/total_ni
g++ -g -Og -march=x86-64 total.cpp -o $b/total_og
run gdb -q -batch -ex 'break total' -ex run -ex 'info args' -ex next -ex next -ex next -ex 'info args' -ex 'info locals' ./$b/total_og
echo "=== 5. mini-c10 的 add_cpu：Debug 和 RelWithDebInfo"
m=../../mini-c10/17-tests
for t in Debug RelWithDebInfo; do
  cmake -S $m -B $b/$t -DCMAKE_BUILD_TYPE=$t > /dev/null; cmake --build $b/$t -j 4 > /dev/null
  echo "--- $t"
  run gdb -q -batch -ex 'set breakpoint pending on' -ex 'break add_cpu' -ex run -ex bt -ex 'info args' -ex next -ex next -ex next -ex 'info locals' -ex 'print a.sizes()' -ex 'print *a.sizes().data_@2' -ex 'print a.use_count()' -ex 'print a.data_ptr<float>()[1]' ./$b/$t/demo
  nm -C $b/$t/libminic10.so | grep -c "add_cpu" | sed 's/^/symbols with add_cpu: /'
done
run gdb -q -batch -ex 'set breakpoint pending on' -ex 'break add.cpp:22' -ex run -ex 'info breakpoints' -ex bt -ex 'info args' -ex 'info locals' -ex 'print pa[1]' -ex finish ./$b/Debug/demo
echo "--- 宏里面的代码：断在宏调用的那一行，一直 continue 到最里层"
run gdb -q -batch -ex 'set breakpoint pending on' -ex 'break add.cpp:18' -ex run -ex 'info breakpoints' -ex continue -ex 'bt 3' -ex continue -ex 'bt 6' -ex 'info locals' -ex 'info args' -ex continue -ex 'bt 6' -ex 'info locals' -ex 'info args' -ex 'print pa[1]' ./$b/Debug/demo
cmake -S $m -B $b/clang -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++ > /dev/null; cmake --build $b/clang -j 4 > /dev/null
run lldb --no-use-colors -b -o 'breakpoint set --file add.cpp --line 22' -o run -o 'breakpoint list' -o bt -o 'frame variable' ./$b/clang/demo
echo "=== 6. 一个变量在哪几条指令里有值（-O2 -g）"
readelf --debug-dump=info $b/total_ni | grep -B1 -A8 'DW_AT_name.*: [spni]$'
run readelf --debug-dump=loc $b/total_ni
run objdump -d -l --no-show-raw-insn -M intel $b/total_ni --disassemble=_Z5totalPKfi
echo "=== 7. watch"
run gdb -q -batch -ex 'break total' -ex run -ex 'watch s' -ex continue -ex continue ./$b/total
