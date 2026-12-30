// 库：导出一个参数里有 std::string 的函数
#include <cstdio>
#include <string>

void check(bool ok, const std::string& msg) { std::printf("check: %d %s\n", ok, msg.c_str()); std::fflush(stdout); }
