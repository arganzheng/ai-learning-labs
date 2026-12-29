// minic10/core/Allocator.cpp
#include "minic10/core/Allocator.h"

#include <cstdio>
#include <cstdlib>

namespace minic10 {

static void cpu_free(void* p) {
  std::printf("  free\n");
  std::free(p);
}

DataPtr cpu_allocate(size_t nbytes) {
  std::printf("  malloc %zu bytes\n", nbytes);
  return DataPtr(std::malloc(nbytes), &cpu_free);
}

}  // namespace minic10
