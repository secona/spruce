#include "spruce/CUDA.h"

namespace spruce {

// -----------------------------------------------------------------------------
// CudaEventTimer
// -----------------------------------------------------------------------------

CudaEventTimer::CudaEvent CudaEventTimer::createEvent() {
  cudaEvent_t event;
  CHECK_CUDA_RT(cudaEventCreate(&event));

  // Create CudaEvent with destroy as the clean up function.
  return CudaEvent(event, cudaEventDestroy);
}

void CudaEventTimer::start() {
  CHECK_CUDA_RT(cudaEventRecord(begin.get(), nullptr));
}

double CudaEventTimer::stop() {
  CHECK_CUDA_RT(cudaEventRecord(end.get(), nullptr));
  CHECK_CUDA_RT(cudaEventSynchronize(end.get()));
  float milliseconds;
  CHECK_CUDA_RT(cudaEventElapsedTime(&milliseconds, begin.get(), end.get()));
  return milliseconds;
}

} // namespace spruce
