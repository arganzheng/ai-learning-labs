#include <cstddef>
#include <cstdio>
#include <vector>

struct IntView {               // c10::IntArrayRef 的最小版
  const long* data;
  size_t size;
  IntView(const std::vector<long>& v) : data(v.data()), size(v.size()) {}
};

long numel(IntView sizes) {
  long n = 1;
  for (size_t i = 0; i < sizes.size; ++i) n *= sizes.data[i];
  return n;
}

int main() {
  std::vector<long> s = {2, 3, 4};
  std::printf("numel=%ld, sizeof(IntView)=%zu\n", numel(s), sizeof(IntView));
}
