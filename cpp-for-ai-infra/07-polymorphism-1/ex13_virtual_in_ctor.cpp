#include <cstdio>

struct Base {
  Base() { init(); }                             // 想让子类自己初始化
  virtual ~Base() = default;
  virtual void init() { std::printf("Base::init\n"); }
};
struct Child : Base {
  void init() override { std::printf("Child::init\n"); }
};

int main() { Child c; }
