# 把实现故意改错，看哪个测试会失败
cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/mutation; rm -rf $b; mkdir -p $b; src=$PWD/../../mini-c10/17-tests
cp -R $src $b/src; cd $b/src; h=minic10/util/intrusive_ptr.h
cmake -S . -B ../out -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Debug > /dev/null
try() {   # try <说明> <文件> <sed 表达式>
  echo "--- $1"; cp $2 $b/save; sed -i "$3" $2; diff $b/save $2 || true
  cmake --build ../out -j 4 > $b/log 2>&1 || { tail -20 $b/log; }
  for t in intrusive_ptr_test dispatcher_test; do ( rc=0; timeout 60 ../out/$t > $b/$t.txt 2>&1 || rc=$?; echo "$t: exit code $rc"; grep -E '^\[  FAILED  \] [A-Z].*ms\)' $b/$t.txt || true ); done
  cp $b/save $2; echo; }
try "原样" $h 's/zzz/zzz/'
try "拷贝时不加计数" $h '/rhs.target_) { retain(); }/s/{ retain(); }/{}/'
try "移动时也加计数" $h 's/{ rhs.target_ = nullptr; }/{ retain(); rhs.target_ = nullptr; }/'
try "计数不是原子的" $h 's/target_->refcount_.fetch_add(1, std::memory_order_relaxed)/target_->refcount_.store(target_->refcount_.load() + 1)/'
try "Meta 的格子登记成 CPU kernel" minic10/ops/add.cpp 's/m.impl("add", \&add_meta)/m.impl("add", \&add_cpu)/'
try "去掉形状检查" minic10/ops/add.cpp '/MINI_CHECK(a.sizes()/d'
cmake --build ../out -j 4 > /dev/null
run ../out/intrusive_ptr_test
run ../out/dispatcher_test
run ctest --test-dir ../out
