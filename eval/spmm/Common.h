#pragma once

#include "../common/CommonSupport.h"

#include <vector>
#include <iostream>

namespace spruce::eval {

inline float denseRhsValue(int row, int col) {
  return 0.25f * (1 + (row % 4 + col % 4) % 4);
}

inline void printSpMMProduct(int m, int n, int k,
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
