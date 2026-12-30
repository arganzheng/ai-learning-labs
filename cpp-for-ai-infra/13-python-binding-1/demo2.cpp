// 同一个模块，用 pybind11 写
#include <pybind11/pybind11.h>

int add(int a, int b) { return a + b; }

PYBIND11_MODULE(demo2, m) {
  m.def("add", &add, "add two ints");
}
