#pragma once

#include "spruce/Tensor.h"
#include "llvm/ADT/SmallVector.h"

#include <string>
#include <vector>

namespace spruce {

/// Einsum class to store information on einsum's inputs and output.
///
/// The main usage of this class is to parse an einsum expression to then figure
/// out the size of the output needed and its shape.
class Einsum {
public:
  std::string einsum;

  llvm::SmallVector<std::string> ins;
  llvm::SmallVector<llvm::SmallVector<int>> insSizes;

  std::string out;
  llvm::SmallVector<int> outSizes;

  /// Distinct input labels in order of first appearance.
  llvm::SmallVector<char> indices;
  /// Free labels in output-axis order, aligned with outSizes.
  llvm::SmallVector<char> parallelIndices;
  /// Input labels absent from the output, in order of first appearance.
  llvm::SmallVector<char> reductionIndices;

  Einsum(std::string einsum, std::vector<Tensor> inputs);
};

} // namespace spruce
