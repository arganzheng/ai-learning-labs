// minic10/ops/ops.h：公开的算子入口
#pragma once
#include "minic10/core/Tensor.h"
#include "minic10/macros/Export.h"

namespace minic10 {

MINI_API Tensor add(const Tensor& a, const Tensor& b);
MINI_API Tensor mul(const Tensor& a, const Tensor& b);

}  // namespace minic10
