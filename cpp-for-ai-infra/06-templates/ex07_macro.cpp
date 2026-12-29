#include <cstdio>

enum class DType { Float, Double };

#define DISPATCH(TYPE, ...)                                                \
  switch (TYPE) {                                                          \
    case DType::Float:  { using scalar_t = float;  __VA_ARGS__(); break; } \
    case DType::Double: { using scalar_t = double; __VA_ARGS__(); break; } \
  }

void show(DType t) {
  DISPATCH(t, [&] { std::printf("%zu bytes\n", sizeof(scalar_t)); })
}

int main() {
  show(DType::Float);
  show(DType::Double);
}
