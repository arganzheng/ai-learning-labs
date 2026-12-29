#include <front/engine.h>
#include <base/device.h>
#include <ops/add.h>
namespace front {
std::string run() {
  return "1 + 2 = " + std::to_string(ops::add(1, 2)) + " on " + base::device_name();
}
}  // namespace front
