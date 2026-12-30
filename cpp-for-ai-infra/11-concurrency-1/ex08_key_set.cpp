#include <cstdio>

// 三个键，数字越大越先处理
enum Key { CPU = 0, ADInplaceOrView = 1, Autograd = 2 };
const char* const names[] = {"CPU", "ADInplaceOrView", "Autograd"};
constexpr unsigned bit(Key k) { return 1u << k; }

thread_local unsigned excluded = 0;      // 这个线程要跳过哪些键

struct ExcludeGuard {
  unsigned saved;
  ExcludeGuard(unsigned keys) : saved(excluded) { excluded = saved | keys; }
  ~ExcludeGuard() { excluded = saved; }
};

void show(const char* where) {
  const unsigned tensor = bit(CPU) | bit(ADInplaceOrView) | bit(Autograd);
  const unsigned keys = tensor & ~excluded;
  int top = 2;
  while (!(keys & (1u << top))) --top;
  std::printf("%-22s excluded=%d%d%d -> %s\n", where, excluded >> 2 & 1, excluded >> 1 & 1,
              excluded & 1, names[top]);
}

int main() {
  show("0. before");
  {
    ExcludeGuard outer(bit(Autograd));
    show("1. outer guard");
    {
      ExcludeGuard inner(bit(Autograd) | bit(ADInplaceOrView));
      show("2. inner guard");
    }
    show("3. inner destroyed");
  }
  show("4. outer destroyed");
}
