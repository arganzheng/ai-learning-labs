#include <cstdio>
#include <cstring>

struct Plain  { double r; double area() const { return 3 * r * r; } };
struct Shape  { virtual double area() const = 0; };
struct Circle : Shape { double r; explicit Circle(double r) : r(r) {} double area() const override { return 3 * r * r; } };
struct Square : Shape { double a; explicit Square(double a) : a(a) {} double area() const override { return a * a; } };

// 对象的前 8 个字节就是 vptr。只为看一眼，正式代码不要这样取
template <class T>
void* vptr_of(const T& obj) {
  void* p;
  std::memcpy(&p, static_cast<const void*>(&obj), sizeof(p));
  return p;
}

int main() {
  std::printf("sizeof(Plain)=%zu sizeof(Circle)=%zu\n", sizeof(Plain), sizeof(Circle));
  Circle a(1), b(2);
  Square c(3);
  std::printf("a %p\nb %p\nc %p\n", vptr_of(a), vptr_of(b), vptr_of(c));
}
