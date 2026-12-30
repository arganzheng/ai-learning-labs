#include <cstdio>
#include <memory>
#include <vector>

struct Shape {
  virtual ~Shape() = default;
  virtual double area() const = 0;                       // = 0：没有实现，子类必须写
  virtual const char* name() const { return "Shape"; }   // 有默认实现，子类可以不写
};

struct Circle : Shape {
  double r;
  explicit Circle(double r) : r(r) {}
  double area() const override { return 3.14159 * r * r; }
  const char* name() const override { return "Circle"; }
};

struct Square : Shape {
  double s;
  explicit Square(double s) : s(s) {}
  double area() const override { return s * s; }         // 没有写 name
};

int main() {
  std::vector<std::unique_ptr<Shape>> shapes;
  shapes.push_back(std::make_unique<Circle>(1.0));
  shapes.push_back(std::make_unique<Square>(2.0));
  for (const auto& s : shapes) std::printf("%s area=%.2f\n", s->name(), s->area());
}
