#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace spruce::eval {

inline void checkCuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

/// Wrapper around CUDA events. This is used to time kernels.
///
/// https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-events
class CudaEventTimer {
  using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                                    decltype(&cudaEventDestroy)>;

  /// Helper to create a CUDA event.
  static CudaEvent createEvent() {
    cudaEvent_t event;
    checkCuda(cudaEventCreate(&event));

    // Create CudaEvent with destroy as the clean up function.
    return CudaEvent(event, cudaEventDestroy);
  }

  /// The start of the timer.
  CudaEvent begin = createEvent();

  /// The end of the timer.
  CudaEvent end = createEvent();

public:
  /// Starts the timer by recording the begin event.
  void start() { checkCuda(cudaEventRecord(begin.get(), nullptr)); }

  /// Stops the timer by recording the end event and subtracting end and begin.
  double stop() {
    checkCuda(cudaEventRecord(end.get(), nullptr));
    checkCuda(cudaEventSynchronize(end.get()));
    float milliseconds;
    checkCuda(cudaEventElapsedTime(&milliseconds, begin.get(), end.get()));
    return milliseconds;
  }
};

} // namespace spruce::eval
