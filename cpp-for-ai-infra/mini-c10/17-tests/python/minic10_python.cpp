// python/minic10_python.cpp：把 Tensor、add、mul、no_grad 暴露给 Python
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>   // std::vector 和 list 互转

#include <cstdint>
#include <optional>
#include <vector>
#include "minic10/core/GradMode.h"
#include "minic10/ops/ops.h"

namespace py = pybind11;
using namespace minic10;

// 参数已经转成 C++ 类型，计算时不再碰 Python 对象，所以可以释放 GIL
static Tensor py_add(const Tensor& a, const Tensor& b) {
  py::gil_scoped_release no_gil;
  return add(a, b);
}
static Tensor py_mul(const Tensor& a, const Tensor& b) {
  py::gil_scoped_release no_gil;
  return mul(a, b);
}

static Tensor from_list(const std::vector<float>& values) {
  Tensor t = empty({static_cast<int64_t>(values.size())}, ScalarType::Float);
  std::copy(values.begin(), values.end(), t.data_ptr<float>());
  return t;
}
static std::vector<float> to_list(const Tensor& t) {
  const float* p = t.data_ptr<float>();
  return std::vector<float>(p, p + t.numel());
}

// with no_grad(): 进入时造一个守卫，退出时销毁它
struct PyNoGrad {
  std::optional<NoGradGuard> guard;
  void enter() { guard.emplace(); }
  void exit(const py::args&) { guard.reset(); }
};

// 模块名必须和文件名一致：_minic10.cpython-312-x86_64-linux-gnu.so
PYBIND11_MODULE(_minic10, m) {
  py::class_<Tensor>(m, "Tensor")
      .def_property_readonly("shape", [](const Tensor& t) { return t.sizes().vec(); })
      .def("tolist", &to_list)
      .def("use_count", &Tensor::use_count);

  m.def("tensor", &from_list, py::arg("values"));
  m.def("add", &py_add, py::arg("a"), py::arg("b"));
  m.def("mul", &py_mul, py::arg("a"), py::arg("b"));

  py::class_<PyNoGrad>(m, "no_grad")
      .def(py::init<>())
      .def("__enter__", &PyNoGrad::enter)
      .def("__exit__", &PyNoGrad::exit);
  m.def("is_grad_enabled", &GradMode::is_enabled);
}
