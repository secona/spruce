// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spgemm/spgemm_example.c

#include "Common.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cusparse.h>
#include <iostream>
#include <memory>
#include <type_traits>

using namespace spruce::eval;

namespace {

void checkCuSparse(cusparseStatus_t status) {
  if (status != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(cusparseGetErrorString(status));
}

using CuSparseHandle = std::unique_ptr<std::remove_pointer_t<cusparseHandle_t>,
                                       decltype(&cusparseDestroy)>;
using CuSparseSpMat =
    std::unique_ptr<std::remove_pointer_t<cusparseSpMatDescr_t>,
                    decltype(&cusparseDestroySpMat)>;
using CuSparseSpGEMM =
    std::unique_ptr<std::remove_pointer_t<cusparseSpGEMMDescr_t>,
                    decltype(&cusparseSpGEMM_destroyDescr)>;

CuSparseSpMat createCSR(int rows, int cols, std::size_t nnz,
                        const DeviceCSR &data) {
  cusparseSpMatDescr_t matrix;
  checkCuSparse(cusparseCreateCsr(
      &matrix, rows, cols, nnz, data.rowOffsets.get(), data.colIndices.get(),
      data.values.get(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  return CuSparseSpMat(matrix, cusparseDestroySpMat);
}

CSRMatrix spgemm(const CSRMatrix &a, const CSRMatrix &b, spruce::eval::CudaEventTimer &timer,
                 BenchmarkSample &sample) {
  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;
  constexpr auto opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto computeType = CUDA_R_32F;
  constexpr auto algorithm = CUSPARSE_SPGEMM_DEFAULT;

  const auto uploadStart = BenchmarkClock::now();
  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  checkCuda(cudaStreamSynchronize(nullptr));

  const auto setupStart = BenchmarkClock::now();
  DeviceCSR dC{allocateDevice<int>(std::size_t(a.rows) + 1), {}, {}};

  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  CuSparseHandle handle(rawHandle, cusparseDestroy);
  auto matA = createCSR(a.rows, a.cols, a.values.size(), dA);
  auto matB = createCSR(b.rows, b.cols, b.values.size(), dB);
  auto matC = createCSR(a.rows, b.cols, 0, dC);

  cusparseSpGEMMDescr_t rawSpGEMMDesc;
  checkCuSparse(cusparseSpGEMM_createDescr(&rawSpGEMMDesc));
  CuSparseSpGEMM spgemmDesc(rawSpGEMMDesc, cusparseSpGEMM_destroyDescr);

  const auto multiplyStart = BenchmarkClock::now();
  timer.start();

  // Query the workspace size, then inspect A and B.
  std::size_t bufferSize1 = 0;
  checkCuSparse(cusparseSpGEMM_workEstimation(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, algorithm, spgemmDesc.get(), &bufferSize1, nullptr));
  // Both execution calls need a non-null buffer even for a zero-byte query.
  auto dBuffer1 =
      allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize1));
  checkCuSparse(cusparseSpGEMM_workEstimation(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, algorithm, spgemmDesc.get(), &bufferSize1, dBuffer1.get()));

  // Query the second workspace size, then compute the intermediate product.
  std::size_t bufferSize2 = 0;
  checkCuSparse(cusparseSpGEMM_compute(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, algorithm, spgemmDesc.get(), &bufferSize2, nullptr));
  auto dBuffer2 =
      allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize2));
  checkCuSparse(cusparseSpGEMM_compute(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, algorithm, spgemmDesc.get(), &bufferSize2, dBuffer2.get()));

  // Size the output CSR storage before copying the product into it.
  std::int64_t rows, cols, nnz;
  checkCuSparse(cusparseSpMatGetSize(matC.get(), &rows, &cols, &nnz));
  if (nnz != 0) {
    dC.colIndices = allocateDevice<int>(nnz);
    dC.values = allocateDevice<float>(nnz);
    checkCuSparse(cusparseCsrSetPointers(matC.get(), dC.rowOffsets.get(),
                                         dC.colIndices.get(), dC.values.get()));
    checkCuSparse(cusparseSpGEMM_copy(
        handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
        matC.get(), computeType, algorithm, spgemmDesc.get()));
  }

  const auto gpu = timer.stop();
  const auto downloadStart = BenchmarkClock::now();
  auto result = nnz == 0 ? emptyProduct(a, b) : dC.download(rows, cols, nnz);
  const auto download = elapsedMilliseconds(downloadStart);

  sample.emplace_back("input-upload",
                      elapsedMilliseconds(uploadStart, setupStart));
  sample.emplace_back("device-setup",
                      elapsedMilliseconds(setupStart, multiplyStart));
  sample.emplace_back("multiply-host",
                      elapsedMilliseconds(multiplyStart, downloadStart));
  sample.emplace_back("gpu-operation", gpu);
  sample.emplace_back("output-download", download);
  return result;
}

} // namespace

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv);
  if (!options.help)
    benchmarkCUDA(options, "cusparse", spgemm);
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
