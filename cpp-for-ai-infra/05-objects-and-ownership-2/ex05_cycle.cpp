#include <cstdio>
#include <memory>

struct B;
struct A { std::shared_ptr<B> b; ~A() { std::printf("~A\n"); } };
struct B { std::shared_ptr<A> a; ~B() { std::printf("~B\n"); } };

struct D;
struct C { std::shared_ptr<D> d; ~C() { std::printf("~C\n"); } };
struct D { std::weak_ptr<C> c;   ~D() { std::printf("~D\n"); } };

int main() {
  {
    auto a = std::make_shared<A>();
    auto b = std::make_shared<B>();
    a->b = b;
    b->a = a;
  }
  std::printf("-- A and B are leaked\n");
  {
    auto c = std::make_shared<C>();
    auto d = std::make_shared<D>();
    c->d = d;
    d->c = c;
  }
  std::printf("-- done\n");
}
