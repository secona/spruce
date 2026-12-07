#pragma once

#include <array>
#include <utility>
#include <vector>

namespace taco {
template <typename T> class Tensor;
}

namespace spruce::eval {

std::array<const char *, 2> matrixPaths(int argc, char **argv);

struct CSRMatrix {
  int rows;
  int cols;
  std::vector<int> rowOffsets;
  std::vector<int> colIndices;
  std::vector<float> values;
};

CSRMatrix copyCSR(const taco::Tensor<float> &tensor);
std::pair<CSRMatrix, CSRMatrix> readSpGEMMInputs(int argc, char **argv);
CSRMatrix emptyProduct(const CSRMatrix &a, const CSRMatrix &b);
void printProduct(const CSRMatrix &result);

} // namespace spruce::eval
