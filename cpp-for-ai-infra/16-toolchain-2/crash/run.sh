cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/crash; rm -rf $b; mkdir -p $b
echo "=== 1. core dump"
echo "ulimit -c: $(ulimit -c)"; cat /proc/sys/kernel/core_pattern
sudo sysctl -w kernel.core_pattern=core.%e
g++ -g -O0 crash.cpp -o $b/crash; cp crash.cpp recurse.cpp $b/; cd $b
run ./crash
ulimit -c unlimited; run ./crash; ls core*
run gdb -q -batch -ex bt -ex 'frame 1' -ex 'info args' -ex 'print *c' -ex 'print numel(c)' ./crash core.crash
echo "=== 2. 没有符号"
cp crash crash_nog; strip crash_nog; run ./crash_nog
run gdb -q -batch -ex bt ./crash_nog core.crash_nog
echo "--- 地址减去加载基址，再用带符号的那一份来查"
run gdb -q -batch -ex 'info proc mappings' ./crash_nog core.crash_nog
pc=$(gdb -q -batch -ex 'p/x $pc' ./crash_nog core.crash_nog 2>/dev/null | awk '/^\$1/{print $3}')
base=$(gdb -q -batch -ex 'info proc mappings' ./crash_nog core.crash_nog 2>/dev/null | awk '/^0x.*crash_nog/{print $1; exit}')
echo "pc=$pc base=$base"; off=$(printf '0x%x' $((pc - base)))
run addr2line -e ./crash -f -C -i $off
echo "=== 3. 无限递归"
g++ -g -O0 recurse.cpp -o recurse; run ./recurse
run gdb -q -batch -ex 'bt 3' -ex 'bt -3' ./recurse core.recurse
echo "=== 4. 栈上的大数组"
g++ -g -O0 -pthread ../../crash/big_local.cpp -o big; ulimit -s; run ./big
echo '$ ulimit -s 2048; ./big'; (ulimit -s 2048; run ./big)
