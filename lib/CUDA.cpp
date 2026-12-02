#include "spruce/CUDA.h"

namespace spruce {

void CuDevice::init() {
  CHECK_CUDA(driver.init(0));
}

} // namespace spruce
