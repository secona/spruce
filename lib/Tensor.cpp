#include "spruce/Tensor.h"

namespace spruce {

// -----------------------------------------------------------------------------
// Tensor
// -----------------------------------------------------------------------------

Tensor::Tensor(std::vector<llvm::BitVector> masks) : masks(std::move(masks)) {}

Tensor Tensor::dense(llvm::ArrayRef<int> shape) {
  std::vector<llvm::BitVector> masks;
  masks.reserve(shape.size());
  for (int extent : shape) {
    if (extent < 0)
      throw std::invalid_argument("tensor extents must be nonnegative");
    masks.emplace_back(extent, true);
  }
  return Tensor(std::move(masks));
}

} // namespace spruce
