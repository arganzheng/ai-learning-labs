// minic10/dispatch/Dispatcher.cpp
#include "minic10/dispatch/Dispatcher.h"

#include "minic10/util/Exception.h"

namespace minic10 {

const KernelFunction& OperatorEntry::lookup(DispatchKey key) const {
  const KernelFunction& kernel = table[static_cast<size_t>(key)];
  MINI_CHECK(kernel.isValid(), "no kernel for ", name, " on ", toString(key));
  return kernel;
}

Dispatcher& Dispatcher::singleton() {
  static Dispatcher instance;   // 第一次调用时构造
  return instance;
}

void Dispatcher::registerDef(const std::string& name, const std::string& at) {
  OperatorEntry& entry = ops_[name];   // 没有就新建一个空的
  MINI_CHECK(entry.def_at.empty(), name, " defined twice: ", entry.def_at, " and ", at);
  entry.name = name;
  entry.def_at = at;
}

void Dispatcher::registerImpl(const std::string& name, DispatchKey key, KernelFunction kernel,
                              const std::string& at) {
  OperatorEntry& entry = ops_[name];
  const size_t i = static_cast<size_t>(key);
  MINI_CHECK(!entry.table[i].isValid(), name, " on ", toString(key), " registered twice: ",
             entry.impl_at[i], " and ", at);
  entry.name = name;
  entry.table[i] = kernel;
  entry.impl_at[i] = at;
}

OperatorHandle Dispatcher::findOp(const std::string& name) const {
  auto it = ops_.find(name);
  MINI_CHECK(it != ops_.end() && !it->second.def_at.empty(), "unknown operator ", name,
             ", is the library that registers it linked in?");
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
