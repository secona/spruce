#include "spruce/CUDA.h"

namespace spruce {

void CuDevice::init() {
  if (ctx)
    return;

  CHECK_CUDA(driver.init(0));
  CHECK_CUDA(driver.deviceGet(&device, 0));
  CUcontext retained;
  CHECK_CUDA(driver.primaryCtxRetain(&retained, device));
  ctx = retained;
}

CuDevice::~CuDevice() {
  if (ctx)
    driver.primaryCtxRelease(device);
}

} // namespace spruce
