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

} // namespace spruce
