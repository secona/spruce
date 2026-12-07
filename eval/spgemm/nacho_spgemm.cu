#include "Common.h"
#include "spgemm_gpu.h"
#include <iostream>

using namespace spruce::eval;

static CSRMatrix multiply(const CSRMatrix &a, const CSRMatrix &b,
                          spruce::CudaEventTimer &timer, BenchmarkSample &sample) {
  const auto uploadStart = BenchmarkClock::now();
  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  checkCuda(cudaStreamSynchronize(nullptr));
  const auto upload = elapsedMilliseconds(uploadStart);

  auto aNnz = static_cast<int>(a.values.size());
  auto bNnz = static_cast<int>(b.values.size());
  spgemm::a_tensor_format<int32_t, float> lhs{
      a.rows,          a.cols, dA.rowOffsets.get(), aNnz, dA.colIndices.get(),
      dA.values.get(), aNnz};
  spgemm::b_tensor_format<int32_t, float> rhs{
      b.rows,          b.cols, dB.rowOffsets.get(), bNnz, dB.colIndices.get(),
      dB.values.get(), bNnz};

  const auto multiplyStart = BenchmarkClock::now();
  timer.start();
  // Match the launch defaults of Nacho's SpGEMM binding.
  auto result = spgemm::spgemm_gpu_i32_f32(lhs, rhs, 256, 256);
  DeviceCSR dC{DevicePtr<int>(result.dim_k_offsets),
               DevicePtr<int>(result.dim_k_indices),
               DevicePtr<float>(result.values)};
  checkCuda(cudaGetLastError());
  const auto gpu = timer.stop();
  const auto downloadStart = BenchmarkClock::now();
  auto output =
      dC.download(result.dim_i_size, result.dim_k_size, result.dim_k_length);
  const auto download = elapsedMilliseconds(downloadStart);

  sample.emplace_back("input-upload", upload);
  sample.emplace_back("multiply-host",
                      elapsedMilliseconds(multiplyStart, downloadStart));
  sample.emplace_back("gpu-operation", gpu);
  sample.emplace_back("output-download", download);
  return output;
}

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv);
  if (!options.help)
    benchmarkCUDA(options, "nacho", multiply);
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
