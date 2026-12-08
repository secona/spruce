#pragma once

#include "taco/tensor.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace spruce::eval {

struct CSRMatrix {
  int rows;
  int cols;
  std::vector<int> rowOffsets;
  std::vector<int> colIndices;
  std::vector<float> values;
};

template <typename T> CSRMatrix copyCSR(const taco::Tensor<T> &tensor) {
  if (tensor.getOrder() != 2)
    throw std::invalid_argument("expected a matrix in CSR format");

  int *rowOffsets, *colIndices;
  T *values;
  taco::getCSRArrays(tensor, &rowOffsets, &colIndices, &values);
  int rows = tensor.getDimension(0);
  int nnz = rowOffsets[rows];
  CSRMatrix matrix{
      rows, tensor.getDimension(1),
      std::vector<int>(rowOffsets, rowOffsets + std::size_t(rows) + 1),
      std::vector<int>(nnz), std::vector<float>(nnz)};
  if (nnz != 0) {
    std::copy_n(colIndices, nnz, matrix.colIndices.begin());
    std::copy_n(values, nnz, matrix.values.begin());
  }
  return matrix;
}

} // namespace spruce::eval
