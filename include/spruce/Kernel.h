#pragma once

#include "spruce/Timing.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

class Tensor; // Adlet tensor

namespace spruce {

struct InputTensor {
  std::string name;
  std::string path;
  std::shared_ptr<::Tensor> adletTensor;

  InputTensor(std::string name, std::string path) : name(name), path(path) {}

  void read();
};

class Kernel {
  std::string einsum;
  std::vector<InputTensor> ins;

  struct CompiledKernel;
  std::mutex compiledMutex;
  std::unique_ptr<CompiledKernel> compiled;

public:
  Kernel(std::string einsum, std::vector<InputTensor> ins);
  ~Kernel();

  /// Generates the host launcher and device PTX.
  Timing compile();
  /// Loads the compiled kernel onto the GPU on its first run.
  Timing run();
};

} // namespace spruce
