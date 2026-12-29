// minic10/util/Exception.h：对照 c10/util/Exception.h
#pragma once
#include <exception>
#include <sstream>
#include <string>
#include "minic10/macros/Export.h"

namespace minic10 {

class MINI_API Error : public std::exception {
  std::string what_;

 public:
  Error(const char* file, int line, const std::string& msg);
  const char* what() const noexcept override;
};

// 把任意多个参数用 << 拼成一个字符串
template <class... Args>
std::string str(const Args&... args) {
  std::ostringstream ss;
  (ss << ... << args);
  return ss.str();
}

}  // namespace minic10

// 必须是宏：要拿到调用处的 __FILE__、__LINE__ 和条件的原文 #cond，
// 而且后面的参数只在条件不成立时才计算。
// __VA_OPT__(,)：写了消息才补上这个逗号，所以 MINI_CHECK(cond) 也能用。
#define MINI_CHECK(cond, ...)                                              \
  do {                                                                     \
    if (!(cond)) {                                                         \
      throw minic10::Error(__FILE__, __LINE__,                             \
                           minic10::str("check failed: " #cond ". " __VA_OPT__(,) __VA_ARGS__)); \
    }                                                                      \
  } while (0)
