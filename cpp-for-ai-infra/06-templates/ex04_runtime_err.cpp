enum class DType { Float, Double };
template <DType D> struct ToCpp;
template <> struct ToCpp<DType::Float>  { using type = float;  };
template <> struct ToCpp<DType::Double> { using type = double; };

void f(DType t) {
  ToCpp<t>::type x = 0;
}

int main() { f(DType::Float); }
