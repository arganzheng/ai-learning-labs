// minic10/core/ScalarType.h：对照 c10/core/ScalarType.h
#pragma once
#include <cstddef>
#include <cstdint>

namespace minic10 {

// 一张表。下面的枚举、两张映射、两个函数都从它展开，加一种 dtype 只改这里。
#define MINI_FORALL_SCALAR_TYPES(_) \
  _(float, Float)                   \
  _(double, Double)                 \
  _(int64_t, Long)

enum class ScalarType {
#define DEFINE_ENUM(ctype, name) name,
  MINI_FORALL_SCALAR_TYPES(DEFINE_ENUM)
#undef DEFINE_ENUM
};

// 枚举 -> 类型：ScalarTypeToCPPType<ScalarType::Float>::type 就是 float
template <ScalarType N>
struct ScalarTypeToCPPType;

// 类型 -> 枚举：CppTypeToScalarType<float>::value 就是 ScalarType::Float
template <class T>
struct CppTypeToScalarType;

#define DEFINE_MAPPING(ctype, name)                           \
  template <>                                                 \
  struct ScalarTypeToCPPType<ScalarType::name> {              \
    using type = ctype;                                       \
  };                                                          \
  template <>                                                 \
  struct CppTypeToScalarType<ctype> {                         \
    static constexpr ScalarType value = ScalarType::name;     \
  };
MINI_FORALL_SCALAR_TYPES(DEFINE_MAPPING)
#undef DEFINE_MAPPING

inline size_t itemsize(ScalarType t) {
  switch (t) {
#define CASE(ctype, name) case ScalarType::name: return sizeof(ctype);
    MINI_FORALL_SCALAR_TYPES(CASE)
#undef CASE
  }
  return 0;
}

inline const char* toString(ScalarType t) {
  switch (t) {
#define CASE(ctype, name) case ScalarType::name: return #name;
    MINI_FORALL_SCALAR_TYPES(CASE)
#undef CASE
  }
  return "Unknown";
}

}  // namespace minic10
