#include <cstddef>
#include <cstdio>
#include "shape.h"

int main() {
  const Shape* s = make_shape();
  std::printf("extension thinks: sizeof=%zu, offsetof(ndim)=%zu\n", sizeof(Shape), offsetof(Shape, ndim));
  std::printf("s->get_ndim()  = %lld\n", static_cast<long long>(s->get_ndim()));
  std::printf("shape_ndim(s)  = %lld\n", static_cast<long long>(shape_ndim(s)));
}
