#include <cstdio>
#include <map>
#include <string>

using Fn = int (*)(int, int);

std::map<std::string, Fn>& table() {             // 第一次调用时才构造
  static std::map<std::string, Fn> t;
  return t;
}

struct Reg {
  Reg(const char* name, Fn f) {
    table()[name] = f;
    std::printf("register %s\n", name);
  }
};

static int add(int a, int b) { return a + b; }
static int mul(int a, int b) { return a * b; }
static const Reg r1{"add", add};                 // main 之前就构造
static const Reg r2{"mul", mul};

int main() {
  std::printf("main start, %zu ops\n", table().size());
  std::printf("%d\n", table().at("mul")(3, 4));
}
