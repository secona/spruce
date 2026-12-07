#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <memory>
#include <stdexcept>
#include <string>

#define CHECK_CUDA(func)                                                       \
  {                                                                            \
    const CUresult status = (func);                                            \
    if (status != CUDA_SUCCESS)                                                \
      throw std::runtime_error(#func " failed with CUDA driver error " +       \
                               std::to_string(status));                        \
  }

#define CHECK_CUDA_RT(func)                                                    \
  {                                                                            \
    const cudaError_t status = (func);                                         \
    if (status != cudaSuccess)                                                 \
      throw std::runtime_error(                                                \
          std::string(#func " failed with CUDA runtime error ") +              \
          cudaGetErrorName(status) + ": " + cudaGetErrorString(status));       \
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

/// Wrapper around CUDA events. This is used to time kernels.
///
/// https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-events
class CudaEventTimer {
  using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                                    decltype(&cudaEventDestroy)>;

  /// Helper to create a CUDA event.
  static CudaEvent createEvent();

  /// The start of the timer.
  CudaEvent begin = createEvent();

  /// The end of the timer.
  CudaEvent end = createEvent();

public:
  /// Starts the timer by recording the begin event.
  void start();

  /// Stops the timer by recording the end event and subtracting end and begin.
  double stop();
};

} // namespace spruce
