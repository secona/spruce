#pragma once

#include "adlet/tensor.hpp"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/StringRef.h"

#include <vector>

namespace spruce {

/// One mask per tensor axis, with one bit per coordinate. A set bit means the
/// slice at that coordinate may contain a nonzero. A scalar has no masks.
class Tensor {
public:
  explicit Tensor(std::vector<llvm::BitVector> masks);
  explicit Tensor(std::string name);
  explicit Tensor(std::shared_ptr<::Tensor>);

  /// Start with every slice potentially nonzero.
  static Tensor dense(llvm::ArrayRef<int> shape);

  /// Read the MTX matrix supplied by path.
  void read(const std::string &path);

  llvm::StringRef getName() const { return name; }
  llvm::ArrayRef<llvm::BitVector> getMasks() const { return masks; }

  llvm::ArrayRef<int> getSizes() const { return adletTensor->sizes; }
  const taco::Tensor<float> &getData() const { return *adletTensor->data; }

  llvm::ArrayRef<SparsityVector> getSparsities() const {
    return adletTensor->sparsities;
  }

private:
  std::string name;
  std::vector<llvm::BitVector> masks;
  std::shared_ptr<::Tensor> adletTensor;
};

using TensorRef = std::reference_wrapper<const Tensor>;

} // namespace spruce
