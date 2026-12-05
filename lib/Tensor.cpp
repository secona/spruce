#include "spruce/Tensor.h"
#include "taco/format.h"

namespace spruce {

// -----------------------------------------------------------------------------
// Tensor
// -----------------------------------------------------------------------------

Tensor::Tensor(std::string name) : name(name) {}
Tensor::Tensor(std::string name, std::vector<int> sizes) : name(name) {
  data = taco::Tensor<float>(name, sizes, taco::Dense);
}

void Tensor::read(const std::string &path) {
  taco::Tensor<double> source(taco::read(path, taco::Sparse));

  data = taco::Tensor<float>(name, source.getDimensions(), source.getFormat());
  for (const auto &[crd, value] : source) {
    data.insert({crd[0], crd[1]}, static_cast<float>(value));
  }
  data.pack();
}

std::vector<__half> Tensor::densifyHalfPrecision(bool colMajor) const {
  const size_t rows = getSizes()[0];
  const size_t cols = getSizes()[1];

  std::vector<__half> values(rows * cols, __float2half(0.0f));

  for (const auto &[coord, value] : getData()) {
    size_t index =
        colMajor ? coord[1] * rows + coord[0] : coord[0] * cols + coord[1];
    values[index] = __float2half(value);
  }

  return values;
}

} // namespace spruce
