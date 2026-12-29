// minic10/core/Dispatch.h：对照 aten/src/ATen/Dispatch.h 的 AT_DISPATCH_FLOATING_TYPES
#pragma once
#include <stdexcept>
#include <string>
#include "minic10/core/ScalarType.h"

// 一个 case：把枚举值换成类型，起名 scalar_t，再调用传进来的 lambda
#define MINI_DISPATCH_CASE(ENUM, ...)                                        \
  case ENUM: {                                                               \
    using scalar_t [[maybe_unused]] = minic10::ScalarTypeToCPPType<ENUM>::type; \
    __VA_ARGS__();                                                           \
    break;                                                                   \
  }

// 三个参数：运行时的 dtype、报错时用的算子名、lambda
#define MINI_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...)                        \
  switch (TYPE) {                                                            \
    MINI_DISPATCH_CASE(minic10::ScalarType::Float, __VA_ARGS__)              \
    MINI_DISPATCH_CASE(minic10::ScalarType::Double, __VA_ARGS__)             \
    default:                                                                 \
      throw std::runtime_error(std::string(NAME) + " not implemented for " + \
                               minic10::toString(TYPE));                     \
  }
