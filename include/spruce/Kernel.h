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
  std::string ptx;

  CUdevice device{};
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr output = 0;

public:
  Kernel(std::string einsum, std::vector<Tensor> ins);
  ~Kernel();

  /// Generates the host launcher and device PTX.
  Timing compile();
  /// Loads the compiled kernel onto the GPU on its first run.
  Timing run();
};

} // namespace spruce
