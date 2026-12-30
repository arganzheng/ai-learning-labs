#include <cstdio>
#include <exception>
#include <string>

struct Error : std::exception {
  std::string msg;
  explicit Error(std::string m) : msg(std::move(m)) {}
  const char* what() const noexcept override { return msg.c_str(); }
};
struct IndexError : Error { using Error::Error; };

int main() {
  try {
    throw IndexError("dim 3 out of range");
  } catch (const IndexError& e) {                // 具体的写在前面
    std::printf("IndexError: %s\n", e.what());
  } catch (const Error& e) {
    std::printf("RuntimeError: %s\n", e.what());
  }
  try {
    throw Error("shape mismatch");
  } catch (const IndexError& e) {
    std::printf("IndexError: %s\n", e.what());
  } catch (const Error& e) {
    std::printf("RuntimeError: %s\n", e.what());
  }
}
