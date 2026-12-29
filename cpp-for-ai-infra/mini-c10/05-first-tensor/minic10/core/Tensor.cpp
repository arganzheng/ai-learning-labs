// minic10/core/Tensor.cpp
#include "minic10/core/Tensor.h"

namespace minic10 {

Tensor empty(std::vector<int64_t> sizes, ScalarType dtype) {
  size_t nbytes = itemsize(dtype);
  for (int64_t s : sizes) nbytes *= static_cast<size_t>(s);
  auto storage = make_intrusive<StorageImpl>(cpu_allocate(nbytes), nbytes);
  return Tensor(make_intrusive<TensorImpl>(std::move(storage), std::move(sizes), dtype));
}

}  // namespace minic10
