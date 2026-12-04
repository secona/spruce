#include "spruce/Tensor.h"

namespace spruce {

// -----------------------------------------------------------------------------
// Tensor
// -----------------------------------------------------------------------------

Tensor::Tensor(std::vector<llvm::BitVector> masks) : masks(std::move(masks)) {}

Tensor::Tensor(std::string name) : name(name) {}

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

void Tensor::read(const std::string &path) {
  taco::Tensor<double> source(taco::read(path, taco::Sparse));
  taco::Tensor<float> matrix(source.getDimensions(), source.getFormat());
  for (const auto &[crd, value] : source) {
    matrix.insert({crd[0], crd[1]}, static_cast<float>(value));
  }
  matrix.pack();

  const std::vector<int> &shape = matrix.getDimensions();

  adletTensor = std::make_shared<::Tensor>(shape, name);
  adletTensor->data = std::make_shared<taco::Tensor<float>>(matrix);

  for (const auto &[crd, v] : *adletTensor->data) {
    if (v == 0.0)
      continue;
    adletTensor->sparsities[0].set(crd[0]);
    adletTensor->sparsities[1].set(crd[1]);
  }
}

} // namespace spruce
