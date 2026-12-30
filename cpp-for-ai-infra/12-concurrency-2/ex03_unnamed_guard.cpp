#include <cstdio>

bool grad = true;

struct NoGrad {
  bool prev;
  NoGrad() : prev(grad) { grad = false; }
  ~NoGrad() { grad = prev; }
};

int main() {
  NoGrad();                              // 没有名字
  std::printf("%d\n", grad);
}
