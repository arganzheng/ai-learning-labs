// minic10/dispatch/Dispatcher.h：对照 aten/src/ATen/core/dispatch/Dispatcher.h
#pragma once
#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>
#include "minic10/core/DispatchKey.h"
#include "minic10/dispatch/KernelFunction.h"

namespace minic10 {

// 一个算子：名字，加上每个 DispatchKey 一格的表
struct OperatorEntry {
  std::string name;
  std::array<KernelFunction, static_cast<size_t>(DispatchKey::NumKeys)> table;

  const KernelFunction& lookup(DispatchKey key) const;   // 空格子就抛异常
};

// 句柄：指向表里的一个 OperatorEntry，不拥有它
class OperatorHandle {
  const OperatorEntry* entry_;

 public:
  explicit OperatorHandle(const OperatorEntry* entry) : entry_(entry) {}
  const std::string& name() const { return entry_->name; }
  const KernelFunction& lookup(DispatchKey key) const { return entry_->lookup(key); }
};

// 从参数里算 key：取所有 Tensor 参数里最大的那个，其他类型的参数不看
inline DispatchKey keyOf(const Tensor& t) { return t.key(); }
template <class T>
DispatchKey keyOf(const T&) { return DispatchKey::CPU; }

class Dispatcher {
  std::map<std::string, OperatorEntry> ops_;   // map 里的元素不会搬家，句柄里的指针一直有效
  Dispatcher() = default;

 public:
  static Dispatcher& singleton();              // 全进程只有一个

  void registerImpl(const std::string& name, DispatchKey key, KernelFunction kernel);
  OperatorHandle findOp(const std::string& name) const;   // 找不到就抛异常

  // 算 key -> 查表 -> 调用
  template <class R, class... Args>
  R call(const OperatorHandle& op, Args... args) const {
    DispatchKey key = std::max({keyOf(args)...});
    return op.lookup(key).template call<R, Args...>(op, std::forward<Args>(args)...);
  }

  // 参数已经在 Stack 里的版本
  void callBoxed(const OperatorHandle& op, Stack& stack) const;
};

}  // namespace minic10
