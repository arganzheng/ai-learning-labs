#include <cstdint>
#include <cstdio>

union Payload { int64_t i; double d; };          // i 和 d 用同一块 8 字节

enum class Tag { Int, Double };
struct Value {
  Tag tag;                                       // 记住现在存的是哪一种
  Payload payload;
};

void print(const Value& v) {
  switch (v.tag) {
    case Tag::Int:    std::printf("int %lld\n", static_cast<long long>(v.payload.i)); break;
    case Tag::Double: std::printf("double %g\n", v.payload.d); break;
  }
}

int main() {
  std::printf("sizeof(Payload)=%zu sizeof(Value)=%zu\n", sizeof(Payload), sizeof(Value));
  Value a{Tag::Int, {.i = 7}};
  Value b{Tag::Double, {.d = 1.5}};
  print(a);
  print(b);
}
