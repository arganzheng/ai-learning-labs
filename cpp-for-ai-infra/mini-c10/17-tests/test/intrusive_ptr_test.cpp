// test/intrusive_ptr_test.cpp：对照 c10/test/util/intrusive_ptr_test.cpp
#include "minic10/util/intrusive_ptr.h"

#include <gtest/gtest.h>
#include <thread>
#include <utility>
#include <vector>

using namespace minic10;

namespace {

// 析构时把计数器加一：不用看内部状态，就知道对象有没有被销毁、销毁了几次
struct Counted : intrusive_ptr_target {
  int* destroyed;
  explicit Counted(int* d) : destroyed(d) {}
  ~Counted() override { ++*destroyed; }
};

}  // namespace

// 防止：新对象的计数从 0 开始，第一次拷贝之后就提前释放
TEST(IntrusivePtr, NewObjectHasOneOwner) {
  int destroyed = 0;
  auto p = make_intrusive<Counted>(&destroyed);
  EXPECT_EQ(p.use_count(), 1u);
}

// 防止：拷贝没有加计数，内层作用域结束就把对象销毁了
TEST(IntrusivePtr, CopySharesTheObject) {
  int destroyed = 0;
  auto p = make_intrusive<Counted>(&destroyed);
  {
    auto q = p;
    EXPECT_EQ(q.get(), p.get());
    EXPECT_EQ(p.use_count(), 2u);
  }
  EXPECT_EQ(p.use_count(), 1u);
  EXPECT_EQ(destroyed, 0);
}

// 防止：移动也加了计数，对象永远不释放
TEST(IntrusivePtr, MoveKeepsTheCount) {
  int destroyed = 0;
  {
    auto p = make_intrusive<Counted>(&destroyed);
    auto q = std::move(p);
    EXPECT_FALSE(p.defined());
    EXPECT_EQ(q.use_count(), 1u);
  }
  EXPECT_EQ(destroyed, 1);
}

// 防止：给自己赋值时先放掉了唯一的引用
TEST(IntrusivePtr, SelfAssignment) {
  int destroyed = 0;
  auto p = make_intrusive<Counted>(&destroyed);
  auto& same = p;
  p = same;
  EXPECT_EQ(p.use_count(), 1u);
  EXPECT_EQ(destroyed, 0);
}

// 防止：计数不是原子的，多线程下加丢了
TEST(IntrusivePtr, CopiesFromManyThreads) {
  int destroyed = 0;
  {
    auto p = make_intrusive<Counted>(&destroyed);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
      threads.emplace_back([p] {
        for (int k = 0; k < 10000; ++k) auto q = p;
      });
    }
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(p.use_count(), 1u);
  }
  EXPECT_EQ(destroyed, 1);
}
