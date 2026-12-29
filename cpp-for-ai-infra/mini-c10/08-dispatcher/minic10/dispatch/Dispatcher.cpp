// minic10/dispatch/Dispatcher.cpp
#include "minic10/dispatch/Dispatcher.h"

#include <stdexcept>

namespace minic10 {

const KernelFunction& OperatorEntry::lookup(DispatchKey key) const {
  const KernelFunction& kernel = table[static_cast<size_t>(key)];
  if (!kernel.isValid()) {
    throw std::runtime_error("no kernel for " + name + " on " + toString(key));
  }
  return kernel;
}

Dispatcher& Dispatcher::singleton() {
  static Dispatcher instance;   // 第一次调用时构造
  return instance;
}

void Dispatcher::registerImpl(const std::string& name, DispatchKey key, KernelFunction kernel) {
  OperatorEntry& entry = ops_[name];   // 没有就新建一个空的
  entry.name = name;
  entry.table[static_cast<size_t>(key)] = kernel;
}

OperatorHandle Dispatcher::findOp(const std::string& name) const {
  auto it = ops_.find(name);
  if (it == ops_.end()) throw std::runtime_error("unknown operator " + name);
  return OperatorHandle(&it->second);
}

void Dispatcher::callBoxed(const OperatorHandle& op, Stack& stack) const {
  DispatchKey key = DispatchKey::CPU;
  for (const IValue& v : stack) {
    if (const Tensor* t = std::get_if<Tensor>(&v)) key = std::max(key, t->key());
  }
  op.lookup(key).callBoxed(op, stack);
}

}  // namespace minic10
