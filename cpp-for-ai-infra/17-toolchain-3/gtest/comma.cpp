#include <gtest/gtest.h>
template <class A, class B> int pick(int x) { return x; }
TEST(Comma, Bad) { EXPECT_EQ(pick<int, int>(1), 1); }
