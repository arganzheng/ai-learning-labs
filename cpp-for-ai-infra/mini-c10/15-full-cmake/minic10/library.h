// minic10/library.h：对照 torch/library.h
#pragma once
#include <type_traits>
#include "minic10/dispatch/Dispatcher.h"
#include "minic10/util/Exception.h"

namespace minic10 {

// 一个 MINI_LIBRARY 或 MINI_LIBRARY_IMPL 块对应一个 Library 对象
class Library {
  const char* file_;
  int line_;
  DispatchKey key_;

 public:
  Library(const char* file, int line, DispatchKey key) : file_(file), line_(line), key_(key) {}

  void def(const char* name) { Dispatcher::singleton().registerDef(name, str(file_, ":", line_)); }

  template <class F>
  void impl(const char* name, F* fn) {
    KernelFunction kernel;
    if constexpr (std::is_same_v<F, BoxedKernel>) {
      kernel = KernelFunction::makeBoxed(fn);      // 从 Stack 取参数的 kernel
    } else {
      kernel = KernelFunction::make(fn);
    }
    Dispatcher::singleton().registerImpl(name, key_, kernel, str(file_, ":", line_));
  }
};

// 它的构造函数运行用户写的那个块。对照 torch::detail::TorchLibraryInit
struct LibraryInit {
  LibraryInit(void (*block)(Library&), const char* file, int line, DispatchKey key) {
    Library lib(file, line, key);
    block(lib);
  }
};

}  // namespace minic10

#define MINI_CONCAT_(a, b) a##b
#define MINI_CONCAT(a, b) MINI_CONCAT_(a, b)

// 展开成三样东西：函数声明、一个静态对象、函数定义的开头。后面的 { ... } 就是函数体。
#define MINI_LIBRARY_BLOCK(fn, obj, KEY, m)                                             \
  static void fn(minic10::Library&);                                                    \
  static const minic10::LibraryInit obj(&fn, __FILE__, __LINE__, minic10::DispatchKey::KEY); \
  static void fn(minic10::Library& m)

// MINI_LIBRARY(m) { m.def("add"); }                登记有哪些算子
#define MINI_LIBRARY(m) \
  MINI_LIBRARY_BLOCK(MINI_CONCAT(mini_def_, __LINE__), MINI_CONCAT(mini_def_init_, __LINE__), CPU, m)
// MINI_LIBRARY_IMPL(CPU, m) { m.impl("add", &f); } 登记某个后端的实现
#define MINI_LIBRARY_IMPL(KEY, m) \
  MINI_LIBRARY_BLOCK(MINI_CONCAT(mini_impl_, __LINE__), MINI_CONCAT(mini_impl_init_, __LINE__), KEY, m)
