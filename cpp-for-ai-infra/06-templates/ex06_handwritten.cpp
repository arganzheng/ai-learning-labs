#include <cstdio>

enum class DType { Float, Double };

template <typename T>
void scale(void* data, int n, double a) {
  T* p = static_cast<T*>(data);
  for (int i = 0; i < n; ++i) p[i] = p[i] * a;
  std::printf("sizeof(T)=%zu p[0]=%g\n", sizeof(T), (double)p[0]);
}

void scale_any(DType t, void* data, int n, double a) {
  switch (t) {
    case DType::Float:  { using scalar_t = float;  scale<scalar_t>(data, n, a); break; }
    case DType::Double: { using scalar_t = double; scale<scalar_t>(data, n, a); break; }
  }
}

int main() {
  float  f[2] = {1, 2};
  double d[2] = {3, 4};
  scale_any(DType::Float, f, 2, 10);
  scale_any(DType::Double, d, 2, 10);
}
