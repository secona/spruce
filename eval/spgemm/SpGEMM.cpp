#include "SpGEMM.h"
#include "taco/tensor.h"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace spruce::eval {

std::array<const char *, 2> matrixPaths(int argc, char **argv) {
  if (argc == 1)
    return {"./data/G11-real.mtx", "./data/G11-real.mtx"};
  if (argc == 3)
    return {argv[1], argv[2]};
  throw std::invalid_argument("usage: " + std::string(argv[0]) +
                              " [A.mtx B.mtx]");
}

namespace {

template <typename T> CSRMatrix copyTacoCSR(const taco::Tensor<T> &tensor) {
  if (tensor.getOrder() != 2)
    throw std::invalid_argument("SpGEMM requires matrices");

  int *rowOffsets, *colIndices;
  T *values;
  taco::getCSRArrays(tensor, &rowOffsets, &colIndices, &values);
  int rows = tensor.getDimension(0);
  int nnz = rowOffsets[rows];
  CSRMatrix matrix{rows, tensor.getDimension(1),
                   std::vector<int>(rowOffsets, rowOffsets + size_t(rows) + 1),
                   std::vector<int>(nnz), std::vector<float>(nnz)};
  if (nnz != 0) {
    std::copy_n(colIndices, nnz, matrix.colIndices.begin());
    std::copy_n(values, nnz, matrix.values.begin());
  }
  return matrix;
}

} // namespace

CSRMatrix copyCSR(const taco::Tensor<float> &tensor) {
  return copyTacoCSR(tensor);
}

std::pair<CSRMatrix, CSRMatrix> readSpGEMMInputs(int argc, char **argv) {
  auto [aPath, bPath] = matrixPaths(argc, argv);
  auto a = copyTacoCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  auto b = copyTacoCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));
  if (a.cols != b.rows)
    throw std::invalid_argument("A's columns must match B's rows");
  return {std::move(a), std::move(b)};
}

CSRMatrix emptyProduct(const CSRMatrix &a, const CSRMatrix &b) {
  return {a.rows, b.cols, std::vector<int>(size_t(a.rows) + 1), {}, {}};
}

void printProduct(const CSRMatrix &result) {
  double sum = std::accumulate(result.values.begin(), result.values.end(), 0.0);
  std::cout << result.rows << 'x' << result.cols
            << " stored=" << result.values.size() << " sum=" << sum << '\n';
}

} // namespace spruce::eval
