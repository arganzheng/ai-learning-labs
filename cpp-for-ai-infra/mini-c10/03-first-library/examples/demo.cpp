// examples/demo.cpp：链接 libminic10 的最小程序
#include <cstdio>
#include "minic10/core/Version.h"

int main() {
  std::printf("mini-c10 %s\n", minic10::version());
}
