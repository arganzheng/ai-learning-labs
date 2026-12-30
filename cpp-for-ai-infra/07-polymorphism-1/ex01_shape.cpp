#include <cstdio>
#include <memory>
#include <vector>

struct Shape {
  virtual ~Shape() = default;
  virtual double area() const = 0;                 // = 0：没有实现，子类必须写
  const char* kind() const { return "Shape"; }     // 没有 virtual
};

struct Circle : Shape {
  double r;
  explicit Circle(double r) : r(r) {}
  double area() const override { return 3.0 * r * r; }   // π 取 3，方便手算
  const char* kind() const { return "Circle"; }
};

struct Square : Shape {
  double a;
  explicit Square(double a) : a(a) {}
  double area() const override { return a * a; }
};

int main() {
  std::vector<std::unique_ptr<Shape>> shapes;
  shapes.push_back(std::make_unique<Circle>(1.0));
  shapes.push_back(std::make_unique<Square>(2.0));
  for (const auto& s : shapes) std::printf("%s area=%g\n", s->kind(), s->area());
}
