#pragma once

#include <cuda.h>
#include <stdexcept>
#include <string>

#define CHECK_CUDA(func)                                                       \
  {                                                                            \
    const CUresult status = (func);                                            \
    if (status != CUDA_SUCCESS)                                                \
      throw std::runtime_error(#func " failed with CUDA driver error " +       \
                               std::to_string(status));                        \
  }

namespace spruce {

/// RAII guard for a CUDA context. Construction of this class pushes the context
/// to the context stack, making it current, while destruction pops the context
/// from the context stack.
struct CurrentContextGuard {
  explicit CurrentContextGuard(CUcontext ctx) {
    CHECK_CUDA(cuCtxPushCurrent(ctx));
  }
  CurrentContextGuard(const CurrentContextGuard &) = delete;
  CurrentContextGuard &operator=(const CurrentContextGuard &) = delete;

  ~CurrentContextGuard() {
    CUcontext popped;
    cuCtxPopCurrent(&popped);
  }
};

} // namespace spruce
