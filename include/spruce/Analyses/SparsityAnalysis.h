#pragma once

#include "spruce/Tensor.h"

#include "llvm/ADT/StringRef.h"

namespace spruce {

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

// Adlet's CMake target defines SIZE_MACRO. Its consumer in Kernel.cpp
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
