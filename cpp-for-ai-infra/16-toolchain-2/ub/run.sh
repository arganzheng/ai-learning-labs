cd "$(dirname "$0")"; . ../common.sh
b=../build/ub; rm -rf $b; mkdir -p $b
for f in oob uaf overflow uninit; do for o in -O0 -O2; do g++ $o $f.cpp -o $b/$f 2>/dev/null; echo "$f $o:"; run ./$b/$f; done; done
echo "=== MALLOC_PERTURB_"; g++ -O0 uaf.cpp -o $b/uaf; MALLOC_PERTURB_=165 run ./$b/uaf
echo "=== ASan"
clang++ -g -O0 -fsanitize=address -fno-omit-frame-pointer oob.cpp -o $b/oob.asan0; run ./$b/oob.asan0
echo "--- -O1：编译器把这次写连同 malloc 一起删了，ASan 没有东西可查"
for f in oob uaf; do clang++ -g -O1 -fsanitize=address -fno-omit-frame-pointer $f.cpp -o $b/$f.asan; run ./$b/$f.asan; done
g++ -g -O0 -fsanitize=address -fno-omit-frame-pointer oob.cpp -o $b/oob.gasan; run ./$b/oob.gasan
echo "=== UBSan"
clang++ -g -O1 -fsanitize=undefined overflow.cpp -o $b/ov; run ./$b/ov
clang++ -g -O1 -fsanitize=undefined -fno-sanitize-recover=all overflow.cpp -o $b/ov2; run ./$b/ov2
echo "=== MSan"
clang++ -g -O1 -fsanitize=memory uninit.cpp -o $b/un; run ./$b/un
echo "=== TSan"
clang++ -g -O1 -fsanitize=thread race.cpp -o $b/race; run ./$b/race
echo "=== ASan 和 TSan 不能一起开"
run clang++ -fsanitize=address,thread oob.cpp -o $b/both
echo "=== 开销"
cat > $b/work.cpp <<'S'
#include <cstdio>
#include <vector>
int main() { std::vector<int> v(1 << 20); long s = 0;
  for (int k = 0; k < 200; ++k) for (size_t i = 0; i < v.size(); ++i) { v[i] += k; s += v[i]; }
  std::printf("%ld\n", s); }
S
for s in none address undefined thread; do x=""; [ $s = none ] || x="-fsanitize=$s"; clang++ -O2 -fno-vectorize $x $b/work.cpp -o $b/work.$s
  /usr/bin/time -f "$s: %es %MKB" ./$b/work.$s > /dev/null; done
