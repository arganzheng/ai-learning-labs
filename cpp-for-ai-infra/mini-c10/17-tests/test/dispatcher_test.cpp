// test/dispatcher_test.cpp
#include "minic10/dispatch/Dispatcher.h"

#include <gtest/gtest.h>
#include "minic10/ops/ops.h"
#include "minic10/util/Exception.h"

using namespace minic10;

namespace {

Tensor full(IntArrayRef sizes, float value) {
  Tensor t = empty(sizes, ScalarType::Float);
  for (int64_t i = 0; i < t.numel(); ++i) t.data_ptr<float>()[i] = value;
  return t;
}

}  // namespace

// 防止：注册代码被链接器丢掉
TEST(Dispatcher, OperatorsAreRegisteredBeforeMain) {
  EXPECT_NO_THROW(Dispatcher::singleton().findOp("add"));
  EXPECT_NO_THROW(Dispatcher::singleton().findOp("mul"));
  EXPECT_THROW(Dispatcher::singleton().findOp("no_such_op"), Error);
}

// 防止：表里的格子填错，CPU 的输入跑到 Meta kernel
TEST(Dispatcher, CpuInputRunsTheCpuKernel) {
  Tensor c = add(full({2, 3}, 1.5f), full({2, 3}, 2.0f));
  EXPECT_EQ(c.key(), DispatchKey::CPU);
  EXPECT_FLOAT_EQ(c.data_ptr<float>()[5], 3.5f);
}

TEST(Dispatcher, MetaInputOnlyComputesTheShape) {
  Tensor m = empty_meta({8, 16}, ScalarType::Float);
  Tensor c = add(m, m);
  EXPECT_EQ(c.key(), DispatchKey::Meta);
  EXPECT_EQ(c.numel(), 128);
}

// 防止：boxed 和 unboxed 两条路径算出不同的结果
TEST(Dispatcher, BoxedCallGivesTheSameResult) {
  Tensor a = full({4}, 3), b = full({4}, 2);
  Stack stack{a, b};
  Dispatcher::singleton().callBoxed(Dispatcher::singleton().findOp("mul"), stack);
  ASSERT_EQ(stack.size(), 1u);
  EXPECT_FLOAT_EQ(std::get<Tensor>(stack[0]).data_ptr<float>()[0], mul(a, b).data_ptr<float>()[0]);
}

// 防止：形状不匹配时越界读，而不是报错
TEST(Dispatcher, ShapeMismatchThrows) {
  EXPECT_THROW(add(full({2}, 1), full({3}, 1)), Error);
}
