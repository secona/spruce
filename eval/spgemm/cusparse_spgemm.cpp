// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spgemm/spgemm_example.c

#include "CudaCSR.h"
#include <algorithm>
#include <cstddef>
#include <cusparse.h>
#include <iostream>
#include <type_traits>

using namespace spruce::eval;

namespace {

void checkCusparse(cusparseStatus_t status) {
  if (status != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(cusparseGetErrorString(status));
}

using Handle = std::unique_ptr<std::remove_pointer_t<cusparseHandle_t>,
                               decltype(&cusparseDestroy)>;
using SparseMatrix =
    std::unique_ptr<std::remove_pointer_t<cusparseSpMatDescr_t>,
                    decltype(&cusparseDestroySpMat)>;
using SpGEMM = std::unique_ptr<std::remove_pointer_t<cusparseSpGEMMDescr_t>,
                               decltype(&cusparseSpGEMM_destroyDescr)>;

SparseMatrix createCSR(int rows, int cols, size_t nnz, const DeviceCSR &data) {
  cusparseSpMatDescr_t matrix;
  checkCusparse(cusparseCreateCsr(
      &matrix, rows, cols, nnz, data.rowOffsets.get(), data.colIndices.get(),
      data.values.get(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  return SparseMatrix(matrix, cusparseDestroySpMat);
}

CSRMatrix spgemm(const CSRMatrix &a, const CSRMatrix &b) {
  if (a.values.empty() || b.values.empty())
    return emptyProduct(a, b);

  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  DeviceCSR dC{allocateDevice<int>(size_t(a.rows) + 1), {}, {}};

  cusparseHandle_t handle;
  checkCusparse(cusparseCreate(&handle));
  Handle context(handle, cusparseDestroy);
  auto matA = createCSR(a.rows, a.cols, a.values.size(), dA);
  auto matB = createCSR(b.rows, b.cols, b.values.size(), dB);
  auto matC = createCSR(a.rows, b.cols, 0, dC);

  cusparseSpGEMMDescr_t spgemmDesc;
  checkCusparse(cusparseSpGEMM_createDescr(&spgemmDesc));
  SpGEMM product(spgemmDesc, cusparseSpGEMM_destroyDescr);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto alg = CUSPARSE_SPGEMM_DEFAULT;

  size_t workBytes = 0;
  checkCusparse(cusparseSpGEMM_workEstimation(
      context.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, product.get(), &workBytes, nullptr));
  // A null workspace pointer queries the size, including for zero-byte
  // requests.
  auto work = allocateDevice<std::byte>(std::max<size_t>(1, workBytes));
  checkCusparse(cusparseSpGEMM_workEstimation(
      context.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, product.get(), &workBytes, work.get()));

  size_t computeBytes = 0;
  checkCusparse(cusparseSpGEMM_compute(
      context.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, product.get(), &computeBytes, nullptr));
  auto workspace = allocateDevice<std::byte>(std::max<size_t>(1, computeBytes));
  checkCusparse(cusparseSpGEMM_compute(
      context.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, product.get(), &computeBytes, workspace.get()));

  int64_t rows, cols, nnz;
  checkCusparse(cusparseSpMatGetSize(matC.get(), &rows, &cols, &nnz));
  if (nnz == 0) {
    checkCuda(cudaStreamSynchronize(nullptr));
    return emptyProduct(a, b);
  }

  dC.colIndices = allocateDevice<int>(nnz);
  dC.values = allocateDevice<float>(nnz);
  checkCusparse(cusparseCsrSetPointers(matC.get(), dC.rowOffsets.get(),
                                       dC.colIndices.get(), dC.values.get()));
  checkCusparse(cusparseSpGEMM_copy(context.get(), op, op, &alpha, matA.get(),
                                    matB.get(), &beta, matC.get(), CUDA_R_32F,
                                    alg, product.get()));
  return dC.download(a.rows, b.cols, nnz);
}

} // namespace

int main(int argc, char **argv) try {
  auto [a, b] = readSpGEMMInputs(argc, argv);
  printProduct(spgemm(a, b));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
