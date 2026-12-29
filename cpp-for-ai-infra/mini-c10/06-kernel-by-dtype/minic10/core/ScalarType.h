// minic10/core/ScalarType.h：对照 c10/core/ScalarType.h
#pragma once
#include <cstddef>
#include <cstdint>

namespace minic10 {

enum class ScalarType { Float, Double, Long };

// 枚举 -> 类型：ScalarTypeToCPPType<ScalarType::Float>::type 就是 float
template <ScalarType N>
struct ScalarTypeToCPPType;            // 通用版本只有声明：没列出的枚举值，一用就编译报错

template <> struct ScalarTypeToCPPType<ScalarType::Float>  { using type = float; };
template <> struct ScalarTypeToCPPType<ScalarType::Double> { using type = double; };
template <> struct ScalarTypeToCPPType<ScalarType::Long>   { using type = int64_t; };

// 类型 -> 枚举：CppTypeToScalarType<float>::value 就是 ScalarType::Float
template <class T>
struct CppTypeToScalarType;

template <> struct CppTypeToScalarType<float>   { static constexpr ScalarType value = ScalarType::Float; };
template <> struct CppTypeToScalarType<double>  { static constexpr ScalarType value = ScalarType::Double; };
template <> struct CppTypeToScalarType<int64_t> { static constexpr ScalarType value = ScalarType::Long; };

inline size_t itemsize(ScalarType t) {
  switch (t) {
    case ScalarType::Float: return sizeof(float);
    case ScalarType::Double: return sizeof(double);
    case ScalarType::Long: return sizeof(int64_t);
  }
  return 0;
}

inline const char* toString(ScalarType t) {
  switch (t) {
    case ScalarType::Float: return "Float";
    case ScalarType::Double: return "Double";
    case ScalarType::Long: return "Long";
  }
  return "Unknown";
}

}  // namespace minic10
