#ifndef SPRUCE_SPRUCE_H
#define SPRUCE_SPRUCE_H

#include "spruce/Timing.h"

#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/IR/MLIRContext.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

class Tensor; // Adlet tensor

namespace mlir {
class ExecutionEngine;
} // namespace mlir

namespace spruce {

/// Initializes everything needed by Spruce to JIT-compile kernels, including
/// CUDA initialization.
void init();

struct InputTensor {
  std::string name;
  std::string path;
  std::shared_ptr<::Tensor> adletTensor;

  InputTensor(std::string name, std::string path) : name(name), path(path) {}

  void read();
};

class Kernel {
  std::string einsum;
  std::string mlirSrc;
  std::vector<InputTensor> ins;

  mlir::MLIRContext mlirContext;

  std::unique_ptr<mlir::ExecutionEngine> engine;
  std::function<void(void **)> kernelFn;

  StridedMemRefType<_Float16, 2> result{};

public:
  Kernel(std::string einsum, std::string mlirSrc, std::vector<InputTensor> ins);
  ~Kernel();

  Timing compile();
  Timing run();

  StridedMemRefType<_Float16, 2> getResult() const { return result; }
};

} // namespace spruce

#endif // SPRUCE_SPRUCE_H
