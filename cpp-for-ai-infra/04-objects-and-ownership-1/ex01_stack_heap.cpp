#include <cstdio>

struct Point { double x, y; };

int main() {
  Point p{1, 2};
  Point q = p;                  // 另一个对象，内容从 p 拷贝
  q.x = 3;
  Point* h = new Point{5, 6};   // 对象在堆上，h 自己在栈上
  std::printf("p.x=%g q.x=%g h->x=%g\n", p.x, q.x, h->x);
  std::printf("p at %p\nq at %p\nh at %p, points to %p\n", (void*)&p, (void*)&q, (void*)&h, (void*)h);
  delete h;
}
