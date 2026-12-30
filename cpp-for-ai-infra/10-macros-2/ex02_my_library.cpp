#include <cstdio>

struct Lib {
  void def(const char* name) { std::printf("def %s\n", name); }
};
struct Init {
  Init(void (*block)(Lib&)) { Lib lib; block(lib); }   // 构造时就调用传进来的函数
};

#define MY_LIBRARY(ns, m)                 \
  static void init_##ns(Lib&);            \
  static const Init reg_##ns(&init_##ns); \
  static void init_##ns(Lib& m)

MY_LIBRARY(myops, m) {
  m.def("foo");
}

int main() { std::printf("main\n"); }
