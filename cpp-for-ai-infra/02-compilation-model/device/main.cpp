// main.cpp
#include <cstdio>
#include "device.h"
int main() {
  Device d{1, 2};
  std::printf("%d %d\n", d.is_cuda(), d.slot());
}
