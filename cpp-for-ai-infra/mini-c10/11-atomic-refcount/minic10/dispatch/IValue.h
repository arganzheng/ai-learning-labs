// minic10/dispatch/IValue.h：对照 aten/src/ATen/core/ivalue.h
#pragma once
#include <cstdint>
#include <variant>
#include <vector>
#include "minic10/core/Tensor.h"

namespace minic10 {

// 能装下任何一种算子参数的盒子。
// c10::IValue 自己维护 tag 和 union；这里用标准库的 std::variant，做的是同一件事。
using IValue = std::variant<Tensor, int64_t, double, bool>;

// boxed 调用用它传参：参数按顺序压入，kernel 弹出参数、压入返回值。
using Stack = std::vector<IValue>;

}  // namespace minic10
