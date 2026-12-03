#pragma once

#include "llvm/ADT/BitVector.h"

#include <vector>

namespace spruce {

/// One mask per tensor axis, with one bit per coordinate. A set bit means the
/// slice at that coordinate may contain a nonzero. A scalar has no masks.
class Tensor {
public:
  explicit Tensor(std::vector<llvm::BitVector> masks);

  /// Start with every slice potentially nonzero.
  static Tensor dense(llvm::ArrayRef<int> shape);

  llvm::ArrayRef<llvm::BitVector> getMasks() const { return masks; }

private:
  std::vector<llvm::BitVector> masks;
};

using TensorRef = std::reference_wrapper<const Tensor>;

} // namespace spruce
