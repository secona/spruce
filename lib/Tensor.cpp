#include "spruce/Tensor.h"
#include "taco/format.h"

namespace spruce {

namespace {

inline float denseRhsValue(int row, int col) {
  return 0.25f * (1 + (row % 4 + col % 4) % 4);
}

} // namespace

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
  for (const auto &[coord, value] : source)
    data.insert(coord.toVector(), static_cast<float>(value));
  data.pack();
}

void Tensor::fillDensely() {
  auto d = getData();
  for (int row = 0; row < getSizes()[0]; ++row)
    for (int col = 0; col < getSizes()[1]; ++col)
      d.insert({row, col}, denseRhsValue(row, col));
  d.pack();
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

bool Tensor::operator==(const Tensor &other) const {
  if (getSizes() != other.getSizes())
    return false;

  auto lhs = data.begin();
  auto rhs = other.data.begin();
  const auto lhsEnd = data.end();
  const auto rhsEnd = other.data.end();

  while (true) {
    while (lhs != lhsEnd && lhs->second == 0.0f)
      ++lhs;
    while (rhs != rhsEnd && rhs->second == 0.0f)
      ++rhs;

    if (lhs == lhsEnd || rhs == rhsEnd)
      return lhs == lhsEnd && rhs == rhsEnd;
    if (*lhs != *rhs)
      return false;

    ++lhs;
    ++rhs;
  }
}

} // namespace spruce
