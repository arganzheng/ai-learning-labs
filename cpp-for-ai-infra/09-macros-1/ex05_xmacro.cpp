#include <cstdint>
#include <cstdio>

#define FORALL_TYPES(_) \
  _(float, Float)       \
  _(double, Double)     \
  _(int64_t, Long)

#define DEFINE_ENUM(ctype, name) name,
enum class DType { FORALL_TYPES(DEFINE_ENUM) };

#define CASE(ctype, name) case DType::name: return #name;
const char* to_string(DType t) {
  switch (t) { FORALL_TYPES(CASE) }
  return "?";
}

#define PRINT_SIZE(ctype, name) std::printf("%s %zu\n", to_string(DType::name), sizeof(ctype));
int main() { FORALL_TYPES(PRINT_SIZE) }
