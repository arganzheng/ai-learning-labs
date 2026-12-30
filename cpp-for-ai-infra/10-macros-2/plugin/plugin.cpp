#include <cstdio>
struct Reg { Reg(const char* name) { std::printf("register %s\n", name); } };
static const Reg r1{"add"};
static const Reg r2{"mul"};
