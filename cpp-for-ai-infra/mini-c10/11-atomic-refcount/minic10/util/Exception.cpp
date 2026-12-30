// minic10/util/Exception.cpp
#include "minic10/util/Exception.h"

namespace minic10 {

Error::Error(const char* file, int line, const std::string& msg)
    : what_(str(msg, "\n  at ", file, ":", line)) {}

const char* Error::what() const noexcept { return what_.c_str(); }

}  // namespace minic10
