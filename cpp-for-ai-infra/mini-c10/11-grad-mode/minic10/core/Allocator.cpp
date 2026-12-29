// minic10/core/Allocator.cpp
#include "minic10/core/Allocator.h"

#include <cstdlib>

namespace minic10 {

DataPtr cpu_allocate(size_t nbytes) {
  return DataPtr(std::malloc(nbytes), &std::free);
}

}  // namespace minic10
