// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spmm_csr/spmm_csr_example.c

#include "../common/CuSparseSupport.h"
#include "Common.h"

#include <cusparse.h>

using namespace spruce::eval;

constexpr float alpha = 1.0f;
constexpr float beta = 0.0f;
constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", false);
  const auto [path, width] = options.paths;

  // -- A matrix in host
  const auto a = readSpmmLhs(path);
  std::vector<__half> aValues(a.values.size());
  std::transform(a.values.begin(), a.values.end(), aValues.begin(),
                 [](float value) { return __float2half(value); });

  // -- Get M, N, and K
  const int n = spmmWidth(width);
  const int m = a.rows, k = a.cols;

  // -- B matrix in host
  std::vector<__half> b(size_t(k) * n);
  for (int row = 0; row < k; ++row)
    for (int col = 0; col < n; ++col)
      b[size_t(row) * n + col] = __float2half(denseRhsValue(row, col));

  // -- Result in host
  std::vector<__half> result(size_t(m) * n);

  // -- Start
  checkCuda(cudaSetDevice(0));
  spruce::eval::CudaEventTimer timer;

  // -- Allocate memory in device
  auto dA = uploadCSR(a, aValues);
  auto dB = upload(b);
  auto dC = allocateDevice<__half>(result.size());

  // -- Create cuSPARSE handle
  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  CuSparseHandle handle(rawHandle, cusparseDestroy);

  // -- Create inputs
  auto matA = createCuSparseCSR(m, k, aValues.size(), dA, CUDA_R_16F);
  auto matB = createCuSparseDense(k, n, dB.get());
  auto matC = createCuSparseDense(m, n, dC.get());

  size_t workspaceBytes = 0;
  checkCuSparse(cusparseSpMM_bufferSize(
      handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, &workspaceBytes));
  auto workspace = allocateDevice<std::byte>(workspaceBytes);

  BenchmarkResults timings;
  benchmark(options, timings, [&] {
    BenchmarkSample sample;

    // -- Actual SpMM computation.
    timer.start();
    checkCuSparse(cusparseSpMM(
        handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
        CUDA_R_32F, alg, workspace.get()));
    const double gpu = timer.stop();

    // -- Copy back SpMM result to host.
    checkCuda(cudaMemcpy(result.data(), dC.get(), result.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));

    return sample;
  });
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
