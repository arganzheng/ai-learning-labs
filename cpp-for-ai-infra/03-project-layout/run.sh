#!/usr/bin/env bash
# 《工程布局》的例子：命名空间查找；layers 小工程分三步搭；PUBLIC / PRIVATE；三种报错。
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD; out=$root/build; rm -rf "$out"; mkdir -p "$out"
title() { echo; echo "######## $*"; }
needed() {   # direct dependencies, system libraries left out
  echo "== $(basename "$1")"
  if [ "$(uname)" = Linux ]; then readelf -d "$1" | grep NEEDED | grep -vE 'libstdc|libc\.so|libgcc|libm\.so' || echo "   (none)"
  else otool -L "$1" | tail -n +2 | grep @rpath | grep -v "$(basename "$1") " || echo "   (none)"; fi
}
link_commands() { grep -E ' -o (lib|app)[a-z.]*|-o app' "$1" | grep -v -- ' -c ' | sed "s#$out/##g" || true; }
build() {   # build <source dir> <build dir> [cmake args]
  local s=$1 b=$2; shift 2
  cmake -S "$s" -B "$b" "$@" > "$b.configure.log" 2>&1 || { cat "$b.configure.log"; return 1; }
  VERBOSE=1 cmake --build "$b" > "$b.log" 2>&1 || { grep -E 'rror|ndefined|referenced' "$b.log" | sed "s#$out/##g"; return 1; }
}
must_fail() { if "$@"; then echo "expected a failure"; exit 1; fi; }

title "1. names"
${CXX:-c++} -std=c++20 names/names.cpp -o "$out/names"; "$out/names" | tee /dev/stderr | grep -qx "1 30"
nm "$out/names" | grep -E 'size|ones'

for s in 1 2 3; do
  title "2.$s layers step $s"
  build "layers/step$s" "$out/step$s"
  link_commands "$out/step$s.log"
  "$out/step$s/app"
  for f in "$out/step$s"/lib*.{so,dylib} "$out/step$s/app"; do if [ -f "$f" ]; then needed "$f"; fi; done
done
echo "== symbols of the empty shell"; nm -gC "$out"/step3/libshell.* || true

title "3. what is really loaded"
if [ "$(uname)" = Linux ]; then ldd "$out/step3/app"; else DYLD_PRINT_LIBRARIES=1 "$out/step3/app" 2>&1 | grep step3; fi

title "4. binding PUBLIC shell"
cp -R layers/step3 "$out/src_public"
sed -i.bak 's/binding PRIVATE shell/binding PUBLIC shell/' "$out/src_public/CMakeLists.txt"
build "$out/src_public" "$out/public"; link_commands "$out/public.log" | tail -1; needed "$out/public/app"

if [ "$(uname)" = Linux ]; then
  title "5. the linker's default: drop libraries no symbol is used from"
  build layers/step3 "$out/asneeded" -DKEEP_UNUSED_LIBS=OFF || true
  for f in "$out/asneeded"/lib*.so "$out/asneeded/app"; do if [ -f "$f" ]; then needed "$f"; fi; done
  "$out/asneeded/app" || true
fi

title "6. errors"
echo "--- a .cpp missing from add_library"
cp -R layers/step2 "$out/src_missing"
sed -i.bak 's# front/engine.cpp##' "$out/src_missing/CMakeLists.txt"
must_fail build "$out/src_missing" "$out/missing"
echo "--- the include directory stopped by PRIVATE"
cp -R layers/step3 "$out/src_include"
sed -i.bak '/target_include_directories(binding/d' "$out/src_include/CMakeLists.txt"
must_fail build "$out/src_include" "$out/include"
echo; echo "all checks passed"
