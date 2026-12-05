#pragma once

#include "spruce/CodegenHost.h"
#include "spruce/Einsum.h"
#include "spruce/Tensor.h"
#include "spruce/Timing.h"

#include <cuda.h>
#include <string>
#include <vector>

namespace spruce {

class Kernel {
  Einsum einsum;
  std::vector<Tensor> ins;

  CodegenHost::LaunchFn launch = nullptr;

  CUdevice device{};
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr output = 0;

public:
  Kernel(std::string einsum, std::vector<Tensor> ins);
  Kernel(const Kernel &) = delete;
  Kernel &operator=(const Kernel &) = delete;

  ~Kernel();

  /// Compiles and loads the device kernel.
  Timing compile();
  /// Launches the compiled kernel.
  Timing run();
};

} // namespace spruce
