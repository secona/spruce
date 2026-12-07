#include "CudaCSR.h"
#include "spgemm_gpu.h"
#include <iostream>

using namespace spruce::eval;

static CSRMatrix multiply(const CSRMatrix &a, const CSRMatrix &b) {
  if (a.values.empty() || b.values.empty())
    return emptyProduct(a, b);

  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  auto aNnz = static_cast<int>(a.values.size());
  auto bNnz = static_cast<int>(b.values.size());
  spgemm::a_tensor_format<int32_t, float> lhs{
      a.rows,          a.cols, dA.rowOffsets.get(), aNnz, dA.colIndices.get(),
      dA.values.get(), aNnz};
  spgemm::b_tensor_format<int32_t, float> rhs{
      b.rows,          b.cols, dB.rowOffsets.get(), bNnz, dB.colIndices.get(),
      dB.values.get(), bNnz};

  // Match the launch defaults of Nacho's SpGEMM binding.
  auto result = spgemm::spgemm_gpu_i32_f32(lhs, rhs, 256, 256);
  DeviceCSR dC{DevicePtr<int>(result.dim_k_offsets),
               DevicePtr<int>(result.dim_k_indices),
               DevicePtr<float>(result.values)};
  checkCuda(cudaGetLastError());
  // The generated kernel allocates its output on the default stream.
  checkCuda(cudaStreamSynchronize(nullptr));
  return dC.download(result.dim_i_size, result.dim_k_size, result.dim_k_length);
}

int main(int argc, char **argv) try {
  auto [a, b] = readSpGEMMInputs(argc, argv);
  printProduct(multiply(a, b));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
