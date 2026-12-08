#pragma once

#include "../common/Benchmark.h"
#include "../common/CSRMatrix.h"

namespace spruce::eval {

inline int spmmWidth(const char *arg) {
  std::string_view value(arg);
  int width;
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, width);
  if (parsed.ec != std::errc{} || parsed.ptr != end || width <= 0)
    throw std::invalid_argument("N must be a positive integer");
  return width;
}

// Every entry is nonzero and exactly representable in FP16.
inline float denseRhsValue(int row, int col) {
  return 0.25f * (1 + (row % 4 + col % 4) % 4);
}

inline CSRMatrix readSpmmLhs(const char *path) {
  auto a = copyCSR(taco::Tensor<double>(taco::read(path, taco::CSR)));
  if (a.rows <= 0 || a.cols <= 0)
    throw std::invalid_argument("A must have positive dimensions");
  return a;
}

inline void printSpmmProduct(int m, int n, int k,
                             const std::vector<float> &result) {
  std::size_t nnz = 0;
  double sum = 0;
  for (float value : result) {
    nnz += value != 0.0f;
    sum += value;
  }
  std::cout << "operation=spmm m=" << m << " n=" << n << " k=" << k << '\n'
            << m << 'x' << n << " nonzero=" << nnz << " sum=" << sum << '\n';
}

} // namespace spruce::eval
