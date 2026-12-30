// check.cpp：assert 在 -DNDEBUG 之后什么都不做
#include <cassert>
#include <cstdio>

int at(const int* p, int i, int n) {
  assert(i < n);
  return p[i];
}

int main() {
  int a[4] = {1, 2, 3, 100};
  std::printf("%d\n", at(a, 3, 3));   // 只该用前 3 个
}
