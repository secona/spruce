#include "spruce/CUDA.h"

void CuDevice::init() {
  CHECK_CUDA(driver.init(0));
}
