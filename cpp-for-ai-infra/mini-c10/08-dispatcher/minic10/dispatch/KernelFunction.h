// minic10/dispatch/KernelFunction.h：对照 aten/src/ATen/core/boxing/KernelFunction.h
#pragma once
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include "minic10/dispatch/IValue.h"

namespace minic10 {

class OperatorHandle;                                       // 定义在 Dispatcher.h
using BoxedKernel = void(const OperatorHandle&, Stack&);    // boxed kernel 的统一签名

// 签名各不相同的 kernel，都装进这同一个类型，才能放进一张表。
class KernelFunction {
  using AnyFn = void (*)();                                 // 存地址用，调用前必须转回原来的类型
  using BoxedCaller = void (*)(AnyFn, const OperatorHandle&, Stack&);

  AnyFn fn_ = nullptr;                          // kernel 的地址，签名已经擦掉
  BoxedCaller boxed_ = nullptr;                 // 知道怎样从 Stack 取参数、再调用 fn_
  const std::type_info* signature_ = nullptr;   // 注册时的签名；boxed kernel 没有，是空

  // 每种签名生成一份。它在编译时记住了 R 和 Args，所以能把 fn_ 转回去。
  template <class R, class... Args>
  struct FromStack {
    static void call(AnyFn fn, const OperatorHandle&, Stack& stack) {
      call(fn, stack, std::index_sequence_for<Args...>{});
    }
    template <size_t... I>                      // I 是 0, 1, 2, ...，第几个参数
    static void call(AnyFn fn, Stack& stack, std::index_sequence<I...>) {
      auto typed = reinterpret_cast<R (*)(Args...)>(fn);
      const size_t first = stack.size() - sizeof...(Args);           // 参数在栈顶的 N 格
      R result = typed(std::get<std::decay_t<Args>>(stack[first + I])...);
      stack.resize(first);                      // 弹出参数
      stack.push_back(std::move(result));       // 压入返回值
    }
  };

  static void callBoxedKernel(AnyFn fn, const OperatorHandle& op, Stack& stack) {
    reinterpret_cast<BoxedKernel*>(fn)(op, stack);
  }

 public:
  // 普通函数：签名从参数推导出来
  template <class R, class... Args>
  static KernelFunction make(R (*fn)(Args...)) {
    KernelFunction k;
    k.fn_ = reinterpret_cast<AnyFn>(fn);
    k.boxed_ = &FromStack<R, Args...>::call;
    k.signature_ = &typeid(R(Args...));
    return k;
  }
  // 本来就从 Stack 取参数的 kernel
  static KernelFunction makeBoxed(BoxedKernel* fn) {
    KernelFunction k;
    k.fn_ = reinterpret_cast<AnyFn>(fn);
    k.boxed_ = &callBoxedKernel;
    return k;
  }

  bool isValid() const { return fn_ != nullptr; }

  // 调用方知道签名
  template <class R, class... Args>
  R call(const OperatorHandle& op, Args... args) const {
    if (signature_ == nullptr) {                // boxed kernel：先装箱，再走 callBoxed
      Stack stack{IValue(std::decay_t<Args>(args))...};
      callBoxed(op, stack);
      return std::get<R>(stack.back());
    }
    if (*signature_ != typeid(R(Args...))) {
      throw std::runtime_error("kernel called with a wrong signature");
    }
    return reinterpret_cast<R (*)(Args...)>(fn_)(std::forward<Args>(args)...);
  }

  // 调用方不知道签名：参数都在 Stack 里
  void callBoxed(const OperatorHandle& op, Stack& stack) const { boxed_(fn_, op, stack); }
};

}  // namespace minic10
