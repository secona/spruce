#ifndef SPRUCE_ANALYSES_SPARSITYANALYSIS_H
#define SPRUCE_ANALYSES_SPARSITYANALYSIS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/StringRef.h"

#include <functional>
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

/// Return a new tensor with one axis for each label to the right of '->'.
/// Intersect the masks from the first matching axis in each operand that
/// carries the label. Reduction labels contribute to shape checking only.
/// An initial output further restricts the result by intersection.
///
/// Chain calls in producer-before-consumer order for a multi-operation graph.
/// \code
/// auto product = propagateEinsum("ik,kj->ij", {a, b});
/// auto result = propagateAdd({product, c});
/// \endcode
/// Invalid shapes or expressions throw std::invalid_argument.
[[nodiscard]] Tensor propagateEinsum(llvm::StringRef expression,
                                     llvm::ArrayRef<TensorRef> inputs,
                                     const Tensor *initialOutput = nullptr);

/// Return the per-axis union for an elementwise sum, intersected with any
/// initial output. All tensors must have the same shape. An empty sum needs an
/// initial output to specify its shape.
[[nodiscard]] Tensor propagateAdd(llvm::ArrayRef<TensorRef> inputs,
                                  const Tensor *initialOutput = nullptr);

} // namespace spruce

// Adlet's CMake target defines SIZE_MACRO. Its existing consumer in Spruce.cpp
// includes the Adlet definitions separately and uses these qualified names.
#ifdef SIZE_MACRO
class Einsum;
class Graph;
class Tensor;
namespace adlet {
using ::Einsum;
using ::Graph;
using ::Tensor;
} // namespace adlet
#endif

#endif // SPRUCE_ANALYSES_SPARSITYANALYSIS_H
