cd "$(dirname "$0")"; . ../common.sh
b=../build/tidy; rm -rf $b; mkdir -p $b; cp *.cpp $b/; cp pytorch.clang-format $b/.clang-format; cd $b
clang-format --version; clang-tidy --version | grep -i version
echo "=== clang-format"; run clang-format before.cpp
run clang-format --dry-run --Werror before.cpp
run clang-format macro.cpp
echo "StatementMacros: [C10_DEFINE_bool]" >> .clang-format; run clang-format macro.cpp
echo "=== clang-tidy"
c='-*,bugprone-*,-bugprone-easily-swappable-parameters,performance-*,modernize-use-nullptr,clang-analyzer-core.*,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays'
run clang-tidy -checks="$c" tidy.cpp -- -std=c++20
run clang-tidy -checks="$c" nolint.cpp -- -std=c++20
cp tidy.cpp fixed.cpp; clang-tidy -checks='-*,modernize-use-nullptr,performance-for-range-copy,performance-unnecessary-value-param' --fix fixed.cpp -- -std=c++20 > /dev/null 2>&1 || true
run diff tidy.cpp fixed.cpp
echo "checks: $(clang-tidy --list-checks -checks='*' | grep -c '^ ')"
for g in bugprone cppcoreguidelines modernize performance readability misc clang-analyzer hicpp; do echo "$g $(clang-tidy --list-checks -checks="-*,$g-*" | grep -c '^ ')"; done
g++ -std=c++20 -Wall -Wextra -c tidy.cpp -o /dev/null 2>&1 | grep warning || true
