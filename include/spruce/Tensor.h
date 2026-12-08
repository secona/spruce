#pragma once

#include "taco/tensor.h"
#include "llvm/ADT/StringRef.h"

#include <cuda_fp16.h>
#include <vector>

namespace spruce {

/// One mask per tensor axis, with one bit per coordinate. A set bit means the
/// slice at that coordinate may contain a nonzero. A scalar has no masks.
class Tensor {
public:
  explicit Tensor(std::string name);
  explicit Tensor(std::string name, std::vector<int> sizes);

  /// Read a sparse tensor in a file format supported by TACO, such as MTX or TNS.
  void read(const std::string &path);

  void fillDensely();

  llvm::StringRef getName() const { return name; }

  const std::vector<int> &getSizes() const { return data.getDimensions(); }

  /// Get the underlying TACO tensor.
  const taco::Tensor<float> &getData() const { return data; }

  /// Densify a sparse matrix into a dense matrix with half precision.
  std::vector<__half> densifyHalfPrecision(bool colMajor) const;

  bool operator==(const Tensor &other) const;

private:
  std::string name;
  taco::Tensor<float> data;
};

using TensorRef = std::reference_wrapper<const Tensor>;

} // namespace spruce
