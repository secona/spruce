// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spgemm/spgemm_example.c

#include <cuda_runtime_api.h>
#include <cusparse.h>
#include <stdio.h>
#include <stdlib.h>
#include <taco/format.h>
#include <taco/tensor.h>
#include <vector>

#define CHECK_CUDA(func)                                                       \
  {                                                                            \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
      printf("%s\n", cudaGetErrorString(status));                              \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  }

#define CHECK_CUSPARSE(func)                                                   \
  {                                                                            \
    cusparseStatus_t status = (func);                                          \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
      printf("%s\n", cusparseGetErrorString(status));                          \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  }

int main(void) {
  taco::Tensor<double> hA(taco::read("./data/G11-real.mtx", taco::CSR));
  taco::Tensor<double> hB(taco::read("./data/G11-real.mtx", taco::CSR));

  int *hA_offs;
  int *hA_cols;
  double *hA_vals;
  taco::getCSRArrays(hA, &hA_offs, &hA_cols, &hA_vals);

  int *hB_offs;
  int *hB_cols;
  double *hB_vals;
  taco::getCSRArrays(hB, &hB_offs, &hB_cols, &hB_vals);

  const int A_nrow = hA.getDimension(0);
  const int A_ncol = hA.getDimension(1);
  const int A_nnz = hA_offs[A_nrow];
  const std::vector<float> aValues(hA_vals, hA_vals + A_nnz);

  const int B_nrow = hB.getDimension(0);
  const int B_ncol = hB.getDimension(1);
  const int B_nnz = hB_offs[B_nrow];
  const std::vector<float> bValues(hB_vals, hB_vals + B_nnz);

  // C = alpha x (A x B) + beta x C
  float alpha = 1.0f;
  float beta = 0.0f;

  cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
  cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
  cudaDataType computeType = CUDA_R_32F;

  // ---------------------------------------------------------------------------
  // Device Memory Management
  // ---------------------------------------------------------------------------

  int *dA_offs, *dA_cols;
  int *dB_offs, *dB_cols;
  int *dC_offs, *dC_cols;
  float *dA_vals, *dB_vals, *dC_vals;

  // -- Allocate A
  CHECK_CUDA(cudaMalloc((void **)&dA_offs, (A_nrow + 1) * sizeof(int)))
  CHECK_CUDA(cudaMalloc((void **)&dA_cols, A_nnz * sizeof(int)))
  CHECK_CUDA(cudaMalloc((void **)&dA_vals, A_nnz * sizeof(float)))

  // -- Allocate B
  CHECK_CUDA(cudaMalloc((void **)&dB_offs, (B_nrow + 1) * sizeof(int)))
  CHECK_CUDA(cudaMalloc((void **)&dB_cols, B_nnz * sizeof(int)))
  CHECK_CUDA(cudaMalloc((void **)&dB_vals, B_nnz * sizeof(float)))

  // -- Allocate C offsets
  CHECK_CUDA(cudaMalloc((void **)&dC_offs, (A_nrow + 1) * sizeof(int)))

  // -- Copy A
  CHECK_CUDA(cudaMemcpy(dA_offs, hA_offs, (A_nrow + 1) * sizeof(int),
                        cudaMemcpyHostToDevice))
  CHECK_CUDA(
      cudaMemcpy(dA_cols, hA_cols, A_nnz * sizeof(int), cudaMemcpyHostToDevice))
  CHECK_CUDA(cudaMemcpy(dA_vals, aValues.data(), A_nnz * sizeof(float),
                        cudaMemcpyHostToDevice))

  // -- Copy B
  CHECK_CUDA(cudaMemcpy(dB_offs, hB_offs, (B_nrow + 1) * sizeof(int),
                        cudaMemcpyHostToDevice))
  CHECK_CUDA(
      cudaMemcpy(dB_cols, hB_cols, B_nnz * sizeof(int), cudaMemcpyHostToDevice))
  CHECK_CUDA(cudaMemcpy(dB_vals, bValues.data(), B_nnz * sizeof(float),
                        cudaMemcpyHostToDevice))

  // ---------------------------------------------------------------------------
  // cuSPARSE Descriptors
  // ---------------------------------------------------------------------------

  cusparseHandle_t handle = NULL;
  cusparseSpMatDescr_t matA, matB, matC;

  // -- Create Handle
  CHECK_CUSPARSE(cusparseCreate(&handle))

  // -- Create sparse matrices
  CHECK_CUSPARSE(cusparseCreateCsr(&matA, A_nrow, A_ncol, A_nnz, dA_offs,
                                   dA_cols, dA_vals, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                   CUDA_R_32F))
  CHECK_CUSPARSE(cusparseCreateCsr(&matB, B_nrow, B_ncol, B_nnz, dB_offs,
                                   dB_cols, dB_vals, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                   CUDA_R_32F))
  CHECK_CUSPARSE(cusparseCreateCsr(&matC, A_nrow, B_ncol, 0, dC_offs, NULL,
                                   NULL, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F))

  // ---------------------------------------------------------------------------
  // SpGEMM Computation
  // ---------------------------------------------------------------------------

  void *dBuffer1 = NULL, *dBuffer2 = NULL;
  size_t bufferSize1 = 0, bufferSize2 = 0;

  // -- Create Descriptor
  cusparseSpGEMMDescr_t spgemmDesc;
  CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemmDesc))

  // -- Ask bufferSize1 bytes for external memory
  CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
      handle, opA, opB, &alpha, matA, matB, &beta, matC, computeType,
      CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, NULL))
  CHECK_CUDA(cudaMalloc((void **)&dBuffer1, bufferSize1))

  // -- Inspect the matrices A and B to understand the memory requirement for
  // the next step
  CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
      handle, opA, opB, &alpha, matA, matB, &beta, matC, computeType,
      CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1))

  // -- Ask bufferSize2 bytes for external memory
  CHECK_CUSPARSE(cusparseSpGEMM_compute(
      handle, opA, opB, &alpha, matA, matB, &beta, matC, computeType,
      CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, NULL))
  CHECK_CUDA(cudaMalloc((void **)&dBuffer2, bufferSize2))

  // -- Compute the intermediate product of A * B
  CHECK_CUSPARSE(cusparseSpGEMM_compute(
      handle, opA, opB, &alpha, matA, matB, &beta, matC, computeType,
      CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2))

  // -- Get matrix C non-zero entries C_nnz
  int64_t C_nrow, C_ncol, C_nnz;
  CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &C_nrow, &C_ncol, &C_nnz))

  // -- Allocate Matrix C
  CHECK_CUDA(cudaMalloc((void **)&dC_cols, C_nnz * sizeof(int)))
  CHECK_CUDA(cudaMalloc((void **)&dC_vals, C_nnz * sizeof(float)))

  // -- Update matC with the new pointers
  CHECK_CUSPARSE(cusparseCsrSetPointers(matC, dC_offs, dC_cols, dC_vals))

  // -- Copy the final products to the matrix C
  CHECK_CUSPARSE(cusparseSpGEMM_copy(handle, opA, opB, &alpha, matA, matB,
                                     &beta, matC, computeType,
                                     CUSPARSE_SPGEMM_DEFAULT, spgemmDesc))

  // -- Destroy matrix/vector descriptors
  CHECK_CUSPARSE(cusparseSpGEMM_destroyDescr(spgemmDesc))
  CHECK_CUSPARSE(cusparseDestroySpMat(matA))
  CHECK_CUSPARSE(cusparseDestroySpMat(matB))
  CHECK_CUSPARSE(cusparseDestroySpMat(matC))
  CHECK_CUSPARSE(cusparseDestroy(handle))

  // ---------------------------------------------------------------------------
  // Device Deallocations
  // ---------------------------------------------------------------------------

  CHECK_CUDA(cudaFree(dBuffer1))
  CHECK_CUDA(cudaFree(dBuffer2))

  CHECK_CUDA(cudaFree(dA_offs))
  CHECK_CUDA(cudaFree(dA_cols))
  CHECK_CUDA(cudaFree(dA_vals))

  CHECK_CUDA(cudaFree(dB_offs))
  CHECK_CUDA(cudaFree(dB_cols))
  CHECK_CUDA(cudaFree(dB_vals))

  CHECK_CUDA(cudaFree(dC_offs))
  CHECK_CUDA(cudaFree(dC_cols))
  CHECK_CUDA(cudaFree(dC_vals))

  return EXIT_SUCCESS;
}
