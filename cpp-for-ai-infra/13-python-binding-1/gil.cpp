// 释放 GIL、重新获取 GIL
#include <pybind11/pybind11.h>
#include <chrono>
#include <thread>

namespace py = pybind11;

void compute() { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }   // 代替一次耗时的计算

void hold() { compute(); }
void release() {
  py::gil_scoped_release no_gil;         // 构造时释放，析构时重新获取
  compute();
}

// 错误：obj 后声明、先析构，那时 GIL 还没重新获取
void bad(py::object arg) {
  py::gil_scoped_release no_gil;
  py::object obj = std::move(arg);
  compute();
}

// C++ 自己的线程调 Python 函数：先获取 GIL
void call_from_thread(py::function callback) {
  std::thread t([&callback] {
    compute();
    py::gil_scoped_acquire gil;
    callback("hello from a C++ thread");
  });
  py::gil_scoped_release no_gil;         // 等的时候释放，否则那个线程永远拿不到
  t.join();
}

PYBIND11_MODULE(gil, m) {
  m.def("hold", &hold);
  m.def("release", &release);
  m.def("bad", &bad);
  m.def("call_from_thread", &call_from_thread);
}
