// minic10/core/ScalarType.h：对照 c10/core/ScalarType.h
#pragma once
#include <cstddef>

namespace minic10 {

enum class ScalarType { Float, Double, Long };

// 一个元素占几个字节
inline size_t itemsize(ScalarType t) {
  switch (t) {
    case ScalarType::Float: return 4;
    case ScalarType::Double: return 8;
    case ScalarType::Long: return 8;
  }
  return 0;
}

}  // namespace minic10
