#include <cstdint>
#include <cstdio>

int64_t numel(const int64_t* sizes, int n) {
  int64_t r = 1;
  for (int i = 0; i < n; ++i) r *= sizes[i];
  return r;
}

int main() {
  int64_t sizes[2] = {int64_t{1} << 40, int64_t{1} << 40};
  std::printf("%lld\n", static_cast<long long>(numel(sizes, 2)));
}
