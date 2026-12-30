#include <cstdio>

struct Bad                 { ~Bad() { std::printf("~Bad\n"); } };
struct BadChild : Bad      { ~BadChild() { std::printf("~BadChild\n"); } };

struct Good                { virtual ~Good() { std::printf("~Good\n"); } };
struct GoodChild : Good    { ~GoodChild() override { std::printf("~GoodChild\n"); } };

int main() {
  Bad* b = new BadChild;
  delete b;                      // 未定义行为；多数时候只运行 ~Bad
  std::printf("--\n");
  Good* g = new GoodChild;
  delete g;
}
