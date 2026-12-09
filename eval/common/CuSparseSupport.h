#include "CommonSupport.h"
#include <cusparse.h>
#include <memory>

inline void checkCuSparse(cusparseStatus_t status) {
  if (status != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(cusparseGetErrorString(status));
}

/// CuSparse descriptor with destroyer.
template <typename T, auto Destroy>
using Descriptor = std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>;

/// CuSparse handle with destroyer.
using CuSparseHandle = Descriptor<cusparseHandle_t, cusparseDestroy>;

/// CuSparse sparse matrix with destroyer.
using CuSparseSpMat = Descriptor<cusparseSpMatDescr_t, cusparseDestroySpMat>;

/// CuSparse dense matrix with destroyer.
using CuSparseDnMat = Descriptor<cusparseDnMatDescr_t, cusparseDestroyDnMat>;

/// CuSparse SpGEMM with destroyer.
using CuSparseSpGEMM =
    Descriptor<cusparseSpGEMMDescr_t, cusparseSpGEMM_destroyDescr>;

template <typename T>
inline CuSparseSpMat
createCuSparseCSR(int rows, int cols, std::size_t nnz,
                  const spruce::eval::DeviceCSRData<T> &data,
                  cudaDataType valueType) {
  cusparseSpMatDescr_t matrix;
  checkCuSparse(cusparseCreateCsr(
      &matrix, rows, cols, nnz, data.rowOffsets.get(), data.colIndices.get(),
      data.values.get(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO, valueType));
  return CuSparseSpMat(matrix, cusparseDestroySpMat);
}

inline CuSparseSpMat createCuSparseCSR(int rows, int cols, std::size_t nnz,
                                       const spruce::eval::DeviceCSR &data) {
  return createCuSparseCSR(rows, cols, nnz, data, CUDA_R_32F);
}

inline CuSparseSpMat createCuSparseCSR(int rows, int cols, std::size_t nnz,
                                       int *rowOffsets, int *colIndices,
                                       void *values, cudaDataType valueType) {
  cusparseSpMatDescr_t matrix;
  checkCuSparse(cusparseCreateCsr(&matrix, rows, cols, nnz, rowOffsets,
                                  colIndices, values, CUSPARSE_INDEX_32I,
                                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                  valueType));
  return CuSparseSpMat(matrix, cusparseDestroySpMat);
}

inline CuSparseDnMat createCuSparseDense(int rows, int cols, __half *data) {
  cusparseDnMatDescr_t matrix;
  checkCuSparse(cusparseCreateDnMat(&matrix, rows, cols, cols, data, CUDA_R_16F,
                                    CUSPARSE_ORDER_ROW));
  return CuSparseDnMat(matrix, cusparseDestroyDnMat);
}

inline CuSparseDnMat createCuSparseDense(int rows, int cols, float *data) {
  cusparseDnMatDescr_t matrix;
  checkCuSparse(cusparseCreateDnMat(&matrix, rows, cols, cols, data, CUDA_R_32F,
                                    CUSPARSE_ORDER_ROW));
  return CuSparseDnMat(matrix, cusparseDestroyDnMat);
}
