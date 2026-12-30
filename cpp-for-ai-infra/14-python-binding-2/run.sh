#!/usr/bin/env bash
# ABI 不一致时会怎样。string 部分需要 Linux + libstdc++（g++）；./run.sh --update 重写 expected*.txt
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
PYTHON=${PYTHON:-python3}
rm -rf build; mkdir -p build
INC="-I$($PYTHON -c "import sysconfig; print(sysconfig.get_path('include'))")"
FLAGS="-std=c++20 -O2 -fPIC"

# 1. 加一个字段，只重编库
shapes() {
  $CXX $FLAGS shape_ext.cpp shape_lib.cpp -o build/shape_v1            # 都是 V1
  echo "== extension V1, library V1"; build/shape_v1
  $CXX $FLAGS -c shape_ext.cpp -o build/ext_v1.o
  $CXX $FLAGS -DV2 -c shape_lib.cpp -o build/lib_v2.o
  $CXX build/ext_v1.o build/lib_v2.o -o build/shape_mixed
  echo "== extension V1, library V2"; build/shape_mixed
  $CXX $FLAGS -DV2 shape_ext.cpp shape_lib.cpp -o build/shape_v2
  echo "== extension V2, library V2"; build/shape_v2
}
shapes > build/out.txt
[ "${1:-}" = "--update" ] && cp build/out.txt expected.txt
diff -u expected.txt build/out.txt && echo "shape example matches expected.txt"

# 2. abi3：只用 limited API，文件名里没有 Python 版本
LD=""; [ "$(uname)" = Darwin ] && LD="-undefined dynamic_lookup"
$CXX $FLAGS -shared $INC $LD -DPy_LIMITED_API=0x030b0000 ../13-python-binding-1/demo.cpp -o build/demo.abi3.so
(cd build && $PYTHON -c "import demo; print(demo.__file__.split('/')[-1], demo.add(2, 3))")

# 3. std::string 的两种布局
if [ "$(uname)" != Linux ] || ! $CXX --version | grep -q "Free Software"; then echo "string example skipped"; exit 0; fi
strings_() {
  for abi in 0 1; do
    $CXX $FLAGS -D_GLIBCXX_USE_CXX11_ABI=$abi string_size.cpp -o build/size && echo "ABI=$abi: $(build/size)"
  done
  $CXX $FLAGS -shared -D_GLIBCXX_USE_CXX11_ABI=1 string_lib.cpp -o build/libstring_lib.so
  echo "== library exports"; nm -D build/libstring_lib.so | grep check | cut -c18-; nm -DC build/libstring_lib.so | grep check | cut -c18-
  for abi in 0 1; do
    $CXX $FLAGS -shared $INC -D_GLIBCXX_USE_CXX11_ABI=$abi string_ext.cpp -Lbuild -lstring_lib -Wl,-rpath,'$ORIGIN' -o build/string_ext.so
    echo "== extension ABI=$abi"; nm -D build/string_ext.so | grep check | sed 's/^ *//'
    (cd build && $PYTHON -c "import string_ext; string_ext.run()" 2>&1 || true) | tail -1 | sed 's# /.*/# #'
  done
  echo "== GLIBCXX versions the library needs"
  $CXX $FLAGS -shared glibcxx.cpp -o build/libglibcxx.so
  objdump -T build/libglibcxx.so | grep GLIBCXX | sed 's/.*(\(GLIBCXX[^)]*\)) */\1  /; s/.*\(GLIBCXX_[0-9.]*\) */\1  /'
}
strings_ | tee build/strings.txt
[ "${1:-}" = "--update" ] && cp build/strings.txt expected.linux.txt
if [ -f expected.linux.txt ]; then diff -u expected.linux.txt build/strings.txt; fi
