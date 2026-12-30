cd "$(dirname "$0")"; . ../common.sh
b=../build/gtest; rm -rf $b; cmake -S . -B $b > /dev/null; cmake --build $b -j 4 > /dev/null
run ./$b/add_test
run ctest --test-dir $b
run ctest --test-dir $b --output-on-failure
run ./$b/add_test --gtest_filter='Add.Pos*'
run ./$b/add_test --gtest_list_tests
run ./$b/more_test
run cmake --build $b --target comma
