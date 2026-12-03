#pragma once

#include "adlet/tensor.hpp"
#include "llvm/ADT/BitVector.h"

#include <vector>

namespace spruce {

/// One mask per tensor axis, with one bit per coordinate. A set bit means the
/// slice at that coordinate may contain a nonzero. A scalar has no masks.
class Tensor {
public:
  explicit Tensor(std::vector<llvm::BitVector> masks);
  explicit Tensor(std::string name, std::string path);

  /// Start with every slice potentially nonzero.
  static Tensor dense(llvm::ArrayRef<int> shape);

  void read();

  llvm::ArrayRef<llvm::BitVector> getMasks() const { return masks; }

  std::string name;
  std::string path;
  std::vector<llvm::BitVector> masks;
  std::shared_ptr<::Tensor> adletTensor;
};

using TensorRef = std::reference_wrapper<const Tensor>;

} // namespace spruce
