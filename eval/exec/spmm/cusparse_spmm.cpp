// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spmm_csr/spmm_csr_example.c

#include "../../common/CuSparseSupport.h"
#include "Common.h"

#include <cusparse.h>

using namespace spruce::eval;

constexpr float alpha = 1.0f;
constexpr float beta = 0.0f;
constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *path = argv[3];
  const char *width = argv[4];

  // -- A matrix in host
  const auto a = copyCSR(taco::Tensor<double>(taco::read(path, taco::CSR)));
  std::vector<__half> aValues(a.values.size());
  std::transform(a.values.begin(), a.values.end(), aValues.begin(),
                 [](float value) { return __float2half(value); });

  // -- Get M, N, and K
  const int m = a.rows;
  const int n = strToInt(width);
  const int k = a.cols;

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
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;

    // -- Actual SpMM computation.
    timer.start();
    checkCuSparse(cusparseSpMM(
        handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
        CUDA_R_32F, alg, workspace.get()));
    const double gpu = timer.stop();
    sample.emplace_back("gpu-operation", gpu);

    // -- Copy back SpMM result to host.
    checkCuda(cudaMemcpy(result.data(), dC.get(), result.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));

    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
