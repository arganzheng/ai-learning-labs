// minic10/ops/ops.h：公开的算子入口
#pragma once
#include "minic10/core/Tensor.h"

namespace minic10 {

Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);

}  // namespace minic10
