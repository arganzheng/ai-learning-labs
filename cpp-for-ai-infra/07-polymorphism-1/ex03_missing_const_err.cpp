struct Shape { virtual double area() const = 0; };
struct Circle : Shape {
  double r = 1;
  double area() { return 3 * r * r; }          // 少了 const
};
int main() { Circle c; }
