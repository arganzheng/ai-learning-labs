#include "add.h"
#include <gtest/gtest.h>

TEST(Add, Positive) {
  EXPECT_EQ(add(2, 3), 5);
}

TEST(Add, Negative) {
  EXPECT_EQ(add(-2, -3), 5);   // 期望值写错了
  EXPECT_EQ(add(-2, 2), 0);
}
