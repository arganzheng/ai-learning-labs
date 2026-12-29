// minic10/ops/ops.h：公开的算子入口
#pragma once
#include "minic10/core/Tensor.h"

namespace minic10 {

Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);

// 手工登记：用算子之前先调用一次
void register_add();
void register_mul();

}  // namespace minic10
