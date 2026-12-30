// C++ 侧留住一个 Tensor；算子里看到的计数
#include <torch/extension.h>
#include <torch/version.h>
#include <vector>

static std::vector<at::Tensor> kept;

static at::Tensor scale(const at::Tensor& x, double alpha) {
  std::printf("inside the kernel: C++ count of x = %zu, GIL held = %d\n", x.use_count(), PyGILState_Check());
  std::fflush(stdout);
  return x * alpha;
}
TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float alpha) -> Tensor", &scale); }

PYBIND11_MODULE(tensors, m) {
  m.def("keep", [](const at::Tensor& t) { kept.push_back(t); });
  m.def("get", [] { return kept.back(); });
  m.def("clear", [] { kept.clear(); });
#if TORCH_VERSION_MINOR >= 14
  // 不经过 Python 变量，看 C++ 留着的那个 Tensor：Python 对象还在不在
  m.def("kept_counts", [] {
    PyObject* obj = kept.back().unsafeGetTensorImpl()->pyobj_slot()->load_pyobj();
    return py::make_tuple(kept.back().use_count(), Py_REFCNT(obj));
  });
#endif
  // 直接读对象里的两个计数，自己不加
  m.def("counts", [](py::handle t) {
    return py::make_tuple(THPVariable_Unpack(t.ptr()).use_count(), Py_REFCNT(t.ptr()));
  });
}
