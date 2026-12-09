#pragma once

#include "./CommonSupport.h"
#include "spgemm_gpu.h"

namespace spruce::eval {

inline CSRMatrix nachoMultiply(const CSRMatrix &a, const CSRMatrix &b,
                               spruce::eval::CudaEventTimer &timer,
                               BenchmarkResults::Sample &sample) {
  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  checkCuda(cudaStreamSynchronize(nullptr));

  auto aNnz = static_cast<int>(a.values.size());
  auto bNnz = static_cast<int>(b.values.size());
  spgemm::a_tensor_format<int32_t, float> lhs{
      a.rows,          a.cols, dA.rowOffsets.get(), aNnz, dA.colIndices.get(),
      dA.values.get(), aNnz};
  spgemm::b_tensor_format<int32_t, float> rhs{
      b.rows,          b.cols, dB.rowOffsets.get(), bNnz, dB.colIndices.get(),
      dB.values.get(), bNnz};

  timer.start();
  // Match the launch defaults of Nacho's SpGEMM binding.
  auto result = spgemm::spgemm_gpu_i32_f32(lhs, rhs, 256, 256);
  DeviceCSR dC{DevicePtr<int>(result.dim_k_offsets),
               DevicePtr<int>(result.dim_k_indices),
               DevicePtr<float>(result.values)};
  checkCuda(cudaGetLastError());
  const auto gpu = timer.stop();
  auto output =
      dC.download(result.dim_i_size, result.dim_k_size, result.dim_k_length);

  sample.emplace_back("gpu-operation", gpu);
  return output;
}

} // namespace spruce::eval
