// scale_shift_cpu 的骨架，把 PyTorch 的类型换成标准库的
#include <cstdio>
#include <vector>

std::vector<float> scale_shift(const std::vector<float>& x, double alpha, double beta) {
  auto out = std::vector<float>(x.size());
  auto work = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
      out[i] = static_cast<float>(alpha) * x[i] + static_cast<float>(beta);
  };
  work(0, x.size());
  return out;
}

int main() {
  for (float v : scale_shift({1, 2, 3}, 2, 10)) std::printf("%g ", v);
  std::printf("\n");
}
