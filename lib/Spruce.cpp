#include "spruce/Spruce.h"
#include "spruce/CUDA.h"
#include "spruce/Codegen.h"

namespace spruce {

void init() {
  CuDriver driver;

  CuDevice device;
  device.driver = driver;
  device.init();

  initializeCodegen();
}

} // namespace spruce
