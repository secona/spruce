#include "spruce/Tensor.h"

namespace spruce {

// -----------------------------------------------------------------------------
// Tensor
// -----------------------------------------------------------------------------

Tensor::Tensor(std::vector<llvm::BitVector> masks) : masks(std::move(masks)) {}

Tensor::Tensor(std::string name, std::string path) : name(name), path(path) {}

Tensor::Tensor(std::shared_ptr<::Tensor> t) : adletTensor(t) {};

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

void Tensor::read() {
  taco::Tensor<double> matrix(taco::read(path, taco::Sparse));
  const std::vector<int> &shape = matrix.getDimensions();

  std::vector<SparsityVector> sparsities(2);
  for (const auto &[crd, v] : matrix) {
    if (v == 0.0)
      continue;
    sparsities[0].set(crd[0]);
    sparsities[1].set(crd[1]);
  }

  adletTensor = std::make_shared<::Tensor>(shape, sparsities, name);
}

} // namespace spruce
