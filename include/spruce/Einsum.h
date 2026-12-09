#pragma once

#include "spruce/Tensor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <map>
#include <string>
#include <vector>

namespace spruce {

/// Einsum class to store information on einsum's inputs and output.
///
/// The main usage of this class is to parse an einsum expression to then figure
/// out the size of the output needed and its shape.
class Einsum {
public:
  /// Original Einstein summation expression.
  std::string einsum;

  /// Operand strings, e.g. "ij,jk->ik" => {"ij","jk"}
  llvm::SmallVector<std::string> ins;

  /// Sizes of input tensors.
  llvm::SmallVector<llvm::SmallVector<int>> insSizes;

  /// Output string, e.g. "ij,jk->ik" => "ik"
  std::string out;

  /// Size of output tensor.
  llvm::SmallVector<int> outSizes;

  /// Distinct input labels in order of first appearance.
  llvm::SmallVector<char> indices;

  /// Free labels in output-axis order, aligned with outSizes.
  llvm::SmallVector<char> parallelIndices;

  /// Input labels absent from the output, in order of first appearance.
  llvm::SmallVector<char> reductionIndices;

  /// Extents of the Einsum. Essentially a map from dimension to its length.
  std::map<char, int> extents;

  /// Parse operand labels before the input tensors are available.
  /// The returned views borrow from expression.
  static llvm::SmallVector<llvm::StringRef>
  parseInputLabels(llvm::StringRef expression);

  Einsum(std::string einsum, std::vector<Tensor> inputs);

  [[nodiscard]] std::map<char, int> getExtents() const { return extents; }

  [[nodiscard]] bool hasReduction() const { return !reductionIndices.empty(); }

  [[nodiscard]] bool isEmptySum() const {
    return llvm::any_of(reductionIndices,
                        [&](char label) { return extents.at(label) == 0; });
  }

  [[nodiscard]] auto operands() const { return llvm::enumerate(ins, insSizes); }
};

} // namespace spruce
