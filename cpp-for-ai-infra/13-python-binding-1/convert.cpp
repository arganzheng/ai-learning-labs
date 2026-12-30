// 自己写一个 type_caster；C++ 异常变成 Python 异常
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace py = pybind11;

struct Point { double x, y; };

namespace pybind11::detail {
template <>
struct type_caster<Point> {
  PYBIND11_TYPE_CASTER(Point, const_name("Point"));   // 声明成员 Point value，和报错时显示的名字

  bool load(handle src, bool) {                       // Python -> C++
    if (!isinstance<tuple>(src) || len(src) != 2) return false;
    tuple t = reinterpret_borrow<tuple>(src);
    value = Point{t[0].cast<double>(), t[1].cast<double>()};
    return true;
  }
  static handle cast(const Point& p, return_value_policy, handle) {   // C++ -> Python
    return make_tuple(p.x, p.y).release();
  }
};
}  // namespace pybind11::detail

Point twice(const Point& p) { return {p.x * 2, p.y * 2}; }
int at(int i) {
  if (i > 2) throw std::out_of_range("index out of range");
  return i * 10;
}
void fail() { throw std::runtime_error("shape mismatch"); }

PYBIND11_MODULE(convert, m) {
  m.def("twice", &twice);
  m.def("at", &at);
  m.def("fail", &fail);
  m.def("kind", [](double) { return "double"; });
  m.def("kind", [](int) { return "int"; });
}
