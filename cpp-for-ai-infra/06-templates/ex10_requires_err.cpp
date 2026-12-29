#include <type_traits>

template <typename T>
  requires std::is_floating_point_v<T>
T half(T x) { return x * T(0.5); }

int main() { half(7); }
