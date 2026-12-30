// minic10/ops/ops.cpp：公开入口只做一件事，交给 Dispatcher。对照 torchgen 生成的 Operators_*.cpp
#include "minic10/ops/ops.h"
#include "minic10/dispatch/Dispatcher.h"

namespace minic10 {

Tensor add(const Tensor& a, const Tensor& b) {
  static const OperatorHandle op = Dispatcher::singleton().findOp("add");   // 只查一次名字
  return Dispatcher::singleton().call<Tensor, const Tensor&, const Tensor&>(op, a, b);
}

Tensor mul(const Tensor& a, const Tensor& b) {
  static const OperatorHandle op = Dispatcher::singleton().findOp("mul");
  return Dispatcher::singleton().call<Tensor, const Tensor&, const Tensor&>(op, a, b);
}

}  // namespace minic10
