#pragma once

#include "spruce/Tensor.h"

#include "adlet/einsum.hpp"
#include "adlet/node.hpp"

#include "llvm/ADT/StringRef.h"

#include <vector>

namespace spruce {

[[nodiscard]] Tensor runSparsityPropagation(llvm::StringRef einsum,
                                            const std::vector<Tensor> &inputs);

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
