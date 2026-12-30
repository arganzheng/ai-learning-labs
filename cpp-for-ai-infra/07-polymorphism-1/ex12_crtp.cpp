#include <cstdio>

template <class Derived>
struct Printer {
  void print() const {
    const Derived& self = static_cast<const Derived&>(*this);   // 基类知道子类是谁
    std::printf("%s area=%g\n", self.name(), self.area());
  }
};

struct Circle : Printer<Circle> {
  double r = 1;
  const char* name() const { return "Circle"; }
  double area() const { return 3 * r * r; }
};
struct Square : Printer<Square> {
  double a = 2;
  const char* name() const { return "Square"; }
  double area() const { return a * a; }
};

int main() {
  Circle{}.print();
  Square{}.print();
  std::printf("sizeof(Circle)=%zu\n", sizeof(Circle));          // 没有 vptr
}
