#include <cstdio>
#include <type_traits>

enum class DType { Float, Double };

template <DType D> struct ToCpp;                                   // 主模板：只声明，不定义
template <> struct ToCpp<DType::Float>  { using type = float;  };   // D = Float 时用这一份
template <> struct ToCpp<DType::Double> { using type = double; };   // D = Double 时用这一份

static_assert(std::is_same_v<ToCpp<DType::Float>::type, float>);
static_assert(std::is_same_v<ToCpp<DType::Double>::type, double>);

int main() {
  ToCpp<DType::Double>::type x = 0.5;
  std::printf("%zu bytes, x=%g\n", sizeof(x), x);
}
