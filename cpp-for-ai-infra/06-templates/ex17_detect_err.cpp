#include <cstdio>
#include <utility>
#include <vector>

template <typename C, typename = decltype(std::declval<C>().begin())>
void print_all(C c) {
  for (auto v : c) std::printf("%g ", v);
}

int main() {
  print_all(std::vector<float>{1, 2});   // 有 begin()，可以
  print_all(7);                          // int 没有 begin()
}
