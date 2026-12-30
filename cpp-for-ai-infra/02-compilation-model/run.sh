#!/usr/bin/env bash
# 《编译模型》里的每个例子。工具输出（nm、报错）随平台不同，所以这里打印出来，
# 只对结论做断言。CXX=g++ / clang++ 换编译器。
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-c++} -std=c++20 -Wall"
root=$PWD; out=$root/build; rm -rf "$out"; mkdir -p "$out"
[ "$(uname)" = Darwin ] && ORIGIN=@loader_path || ORIGIN='$ORIGIN'
title() { echo; echo "######## $*"; }
run() { echo "\$ $*" | sed "s#$out/##g"; "$@"; }
must_fail() { echo "\$ $*" | sed "s#$out/##g"; if "$@" 2>&1; then echo "expected a failure"; exit 1; fi; }

title "1. four stages"
$CXX --version | head -1
cd "$root/add"
run $CXX -E -P add.cpp
run $CXX -S -O1 main.cpp -o "$out/main.s"; grep -nE 'add' "$out/main.s" | head -5
run $CXX -fPIC -c add.cpp -o "$out/add.o"
run $CXX -c main.cpp -o "$out/main.o"
run nm -C "$out/add.o"
run nm -C "$out/main.o"
run nm "$out/add.o"
cd "$out"; run $CXX main.o add.o -o app; ./app | tee /dev/stderr | grep -qx 6
if command -v objdump >/dev/null; then       # the call before and after relocation
  echo "== main.o"; objdump -d -r -C main.o | grep -A1 'call'
  echo "== app"; objdump -d -C app | grep -E 'call.*<add'
fi
run nm -C app | grep -E ' (add|twice|check|main)'

# Where the linked program sits in a running process (gdb turns address randomization off).
show_process() {
  gdb -batch -iex 'set debuginfod enabled off' -ex 'catch syscall exit_group' -ex run \
      -ex 'info proc mappings' -ex "disassemble /r 'twice(int)'" -ex "info symbol 'add(int, int)'" \
      -ex "print (void*) 'add(int, int)'" -ex 'print $sp' "$1" 2>&1
}
if [ "$(uname)" = Linux ] && command -v gdb >/dev/null; then
  title "1a. app in memory"
  show_process ./app | tee maps.txt
  grep -q '\[stack\]' maps.txt
fi

title "2. a shared library, and how the program finds it"
run $CXX -shared -o libadd.so add.o
run $CXX main.o -L. -ladd -o app2
if [ "$(uname)" = Linux ]; then
  must_fail ./app2
  run ldd app2; run readelf -d app2 | grep -E 'NEEDED|RUNPATH|RPATH'
else
  run otool -L app2
fi
run $CXX main.o -L. -ladd "-Wl,-rpath,$ORIGIN" -o app3
./app3 | tee /dev/stderr | grep -qx 6
if [ "$(uname)" = Linux ]; then
  run ldd app3; run readelf -d app3 | grep -E 'NEEDED|RUNPATH|RPATH'
  run env LD_LIBRARY_PATH=. ./app2
  if command -v gdb >/dev/null; then show_process ./app3 | tee maps3.txt; grep -q libadd.so maps3.txt; fi
fi
$CXX "$root/add/find.cpp" -ldl -o find; ./find | tee find.txt
grep -qx "add: not found" find.txt; grep -qx "_Z3addii: found" find.txt

title "3. a class split into .h and .cpp"
cd "$root/device"; run $CXX main.cpp device.cpp -o "$out/device"; "$out/device" | tee /dev/stderr | grep -qx "1 102"

title "4. inline: two different definitions"
cd "$root/limit"
for opt in -O0 -O2; do
  $CXX $opt -DLIMIT=4 -c a.cpp -o "$out/a$opt.o"
  $CXX $opt -DLIMIT=8 -c b.cpp -o "$out/b$opt.o"
  $CXX "$out/a$opt.o" "$out/b$opt.o" -o "$out/ab"; $CXX "$out/b$opt.o" "$out/a$opt.o" -o "$out/ba"
  echo "$opt  a.o b.o: $("$out/ab")   b.o a.o: $("$out/ba")"
done

title "5. visibility"
cd "$root/visibility"
run $CXX -fPIC -fvisibility=hidden -c lib.cpp -o "$out/lib.o"
run nm -C "$out/lib.o"
run $CXX -shared "$out/lib.o" -o "$out/libvis.so"
if [ "$(uname)" = Linux ]; then run nm -DC "$out/libvis.so"; else run nm -gC "$out/libvis.so"; fi
run $CXX use_exported.cpp -L"$out" -lvis "-Wl,-rpath,$ORIGIN" -o "$out/ok"; "$out/ok" | grep -qx 3
must_fail $CXX use_unmarked.cpp -L"$out" -lvis -o "$out/bad"

title "5a. a static library: only the referenced .o is taken"
cd "$root/archive"
for f in add mul main; do $CXX -c $f.cpp -o "$out/ar_$f.o"; done
run ar rcs "$out/libops.a" "$out/ar_add.o" "$out/ar_mul.o"
run $CXX "$out/ar_main.o" -L"$out" -lops -o "$out/ar_app"; "$out/ar_app"
run nm -C "$out/ar_app" | grep -E ' T (add|mul|main|_main)'
if nm -C "$out/ar_app" | grep -q 'mul('; then echo "mul should not be there"; exit 1; fi

PYCONFIG=${PYCONFIG:-python3-config}
if command -v "$PYCONFIG" >/dev/null; then
  title "5b. PyMODINIT_FUNC exports the function by itself"
  cd "$root/pyinit"
  [ "$(uname)" = Darwin ] && undef="-undefined dynamic_lookup" || undef=""
  run ${CC:-cc} -fPIC -fvisibility=hidden $("$PYCONFIG" --includes) -shared $undef demo.c -o "$out/demo.so"
  if [ "$(uname)" = Linux ]; then nm -D "$out/demo.so" | grep ' T '; else nm -gU "$out/demo.so"; fi
  (cd "$out" && "${PYCONFIG%-config}" -c 'import demo; print(demo)')
  # the file name must match PyInit_<name>
  cp "$out/demo.so" "$out/fast_ops.so"
  must_fail "${PYCONFIG%-config}" -c "import sys; sys.path.insert(0, '$out'); import fast_ops"
fi

title "6. error messages"
cd "$root/errors"
for f in 1_no_header 2_no_declaration 3_no_definition 6_incomplete 7_no_semicolon; do
  must_fail $CXX $f.cpp -o "$out/x"
done
must_fail $CXX 3_no_definition.cpp 4_other_signature.cpp -o "$out/x"
must_fail $CXX 5_a.cpp 5_b.cpp -o "$out/x"
echo; echo "all checks passed"
