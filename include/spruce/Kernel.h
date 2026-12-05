#pragma once

#include "spruce/CodegenHost.h"
#include "spruce/Tensor.h"
#include "spruce/Timing.h"

#include <cuda.h>
#include <memory>
#include <string>
#include <vector>

namespace spruce {

class Kernel {
  std::string einsum;
  std::vector<Tensor> ins;

  std::unique_ptr<llvm::orc::LLJIT> jit;
  CodegenHost::LaunchFn launch = nullptr;

  CUdevice device{};
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr output = 0;

public:
  Kernel(std::string einsum, std::vector<Tensor> ins);
  ~Kernel();

  /// Compiles and loads the device kernel.
  Timing compile();
  /// Launches the compiled kernel.
  Timing run();
};

} // namespace spruce
