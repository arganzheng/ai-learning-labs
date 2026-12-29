#include <cstdio>

int main() {
  int n = 5;
  auto by_value = [=] { return n; };
  auto by_ref   = [&] { return n; };
  n = 9;
  std::printf("by_value: %d, by_ref: %d\n", by_value(), by_ref());
}
