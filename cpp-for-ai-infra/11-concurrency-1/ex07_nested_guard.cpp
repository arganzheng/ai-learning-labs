#include <cstdio>

bool grad = true;

struct SetTrue {                         // 错误：析构时写死成 true
  SetTrue() { grad = false; }
  ~SetTrue() { grad = true; }
};
struct Restore {                         // 正确：恢复成进来之前的值
  bool prev;
  Restore() : prev(grad) { grad = false; }
  ~Restore() { grad = prev; }
};

template <class Guard>
void nested(const char* name) {
  Guard outer;
  { Guard inner; }
  std::printf("%s: after the inner guard, grad=%d\n", name, grad);
}

int main() {
  nested<SetTrue>("SetTrue");
  nested<Restore>("Restore");
}
