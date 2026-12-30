#include <cstdio>
struct Reg { Reg(const char* name) { std::printf("%s\n", name); } };
#define JOIN1(a, b) a##b
#define JOIN2(a, b) JOIN1(a, b)
#define REGISTER(name) static const Reg JOIN2(r_, __COUNTER__)(name);
REGISTER("add")                                  // 变量名 r_0
REGISTER("mul")                                  // 变量名 r_1
int main() {}
