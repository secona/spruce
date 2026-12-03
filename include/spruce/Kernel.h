#pragma once

#include "spruce/Timing.h"
#include "spruce/Tensor.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

class Tensor; // Adlet tensor

namespace spruce {

class Kernel {
  std::string einsum;
  std::vector<Tensor> ins;

  struct CompiledKernel;
  std::mutex compiledMutex;
  std::unique_ptr<CompiledKernel> compiled;

public:
  Kernel(std::string einsum, std::vector<Tensor> ins);
  ~Kernel();

  /// Generates the host launcher and device PTX.
  Timing compile();
  /// Loads the compiled kernel onto the GPU on its first run.
  Timing run();
};

} // namespace spruce
