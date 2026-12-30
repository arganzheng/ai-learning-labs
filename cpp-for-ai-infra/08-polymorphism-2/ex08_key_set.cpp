#include <bit>
#include <cstdint>
#include <cstdio>

enum Key { None, CPU, CUDA, Autograd };          // 值越大，优先级越高
const char* names[] = {"None", "CPU", "CUDA", "Autograd"};

uint64_t bit(Key k) { return uint64_t{1} << (k - 1); }           // 每个 key 占一位
Key highest(uint64_t set) { return static_cast<Key>(64 - std::countl_zero(set)); }

void add(uint64_t a, uint64_t b, uint64_t excluded = 0) {
  uint64_t set = (a | b) & ~excluded;            // 所有参数的 key 合在一起，再去掉排除的
  Key k = highest(set);
  std::printf("%s\n", names[k]);
  if (k == Autograd) add(a, b, bit(Autograd));   // 记录完梯度信息，再分发一次
}

int main() {
  uint64_t x = bit(CUDA) | bit(Autograd);        // 在 GPU 上、要经过自动求导
  uint64_t y = bit(CUDA);
  add(x, y);
  std::printf("--\n");
  add(y, y);
}
