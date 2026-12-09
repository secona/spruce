#pragma once

#include "../../common/CommonSupport.h"

#include <cstddef>
#include <cuda_runtime_api.h>
#include <iostream>
#include <numeric>
#include <vector>

namespace spruce::eval {

inline void printSpGEMMProduct(const CSRMatrix &result) {
  double sum = std::accumulate(result.values.begin(), result.values.end(), 0.0);
  std::cout << result.rows << 'x' << result.cols
            << " stored=" << result.values.size() << " sum=" << sum << '\n';
}

} // namespace spruce::eval
