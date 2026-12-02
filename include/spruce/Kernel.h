#pragma once

#include "spruce/Timing.h"

#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/IR/MLIRContext.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class Tensor; // Adlet tensor

namespace mlir {
class ExecutionEngine;
} // namespace mlir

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

  StridedMemRefType<_Float16, 2> result{};

public:
  Kernel(std::string einsum, std::vector<InputTensor> ins);
  ~Kernel();

  /// Generates the host launcher and device PTX.
  Timing compile();
  /// Loads the compiled kernel onto the GPU on its first run.
  Timing run();

  StridedMemRefType<_Float16, 2> getResult() const { return result; }
};

} // namespace spruce
