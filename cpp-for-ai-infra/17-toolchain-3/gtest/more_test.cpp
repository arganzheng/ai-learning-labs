#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

// EXPECT 失败后继续，ASSERT 失败后离开这个测试
TEST(Macros, Expect) {
  std::vector<int> v = {1, 2};
  EXPECT_EQ(v.size(), 3u) << "after EXPECT";
  EXPECT_EQ(v[0], 9);
}
TEST(Macros, Assert) {
  std::vector<int> v;
  ASSERT_FALSE(v.empty());
  EXPECT_EQ(v[0], 9);          // 走不到这里，否则越界
}
TEST(Macros, Throw) {
  EXPECT_THROW(throw std::runtime_error("x"), std::runtime_error);
  EXPECT_THROW(throw 1, std::runtime_error);
}

// 公共的准备和清理放进一个类
class Buffer : public testing::Test {
 protected:
  void SetUp() override { data.assign(4, 1.0f); }
  std::vector<float> data;
};
TEST_F(Buffer, StartsFilled) { EXPECT_FLOAT_EQ(data[3], 1.0f); }
TEST_F(Buffer, IsFreshEveryTime) { data[0] = 5; EXPECT_EQ(data.size(), 4u); }

// 同一个测试换几组参数
class Sizes : public testing::TestWithParam<int> {};
TEST_P(Sizes, VectorHasThatSize) { EXPECT_EQ(std::vector<int>(GetParam()).size(), static_cast<size_t>(GetParam())); }
INSTANTIATE_TEST_SUITE_P(Small, Sizes, testing::Values(0, 1, 7));
