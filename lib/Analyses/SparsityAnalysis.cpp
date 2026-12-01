#include "spruce/Analyses/SparsityAnalysis.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace spruce {

Tensor::Tensor(std::vector<llvm::BitVector> masks) : masks(std::move(masks)) {}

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

namespace {

void checkSameShape(llvm::ArrayRef<llvm::BitVector> lhs,
                    llvm::ArrayRef<llvm::BitVector> rhs) {
  if (!llvm::equal(lhs, rhs, [](const auto &a, const auto &b) {
        return a.size() == b.size();
      }))
    throw std::invalid_argument("tensor shapes must match");
}

Tensor refineOutput(std::vector<llvm::BitVector> masks,
                    const Tensor *initialOutput) {
  if (initialOutput) {
    checkSameShape(masks, initialOutput->getMasks());
    for (auto [mask, initial] :
         llvm::zip_equal(masks, initialOutput->getMasks()))
      mask &= initial;
  }
  return Tensor(std::move(masks));
}

} // namespace

Tensor propagateEinsum(llvm::StringRef expression,
                       llvm::ArrayRef<TensorRef> inputs,
                       const Tensor *initialOutput) {
  size_t arrow = expression.find("->");
  if (arrow == llvm::StringRef::npos)
    throw std::invalid_argument("einsum requires an explicit '->'");

  llvm::SmallVector<llvm::StringRef> inputLabels;
  expression.take_front(arrow).split(inputLabels, ',');
  llvm::StringRef outputLabels = expression.drop_front(arrow + 2).trim();
  if (inputLabels.size() != inputs.size())
    throw std::invalid_argument("einsum operand count differs from expression");

  llvm::DenseMap<char, unsigned> extents;
  for (auto [labels, input] : llvm::zip_equal(inputLabels, inputs)) {
    labels = labels.trim();
    auto axes = input.get().getMasks();
    if (labels.size() != axes.size())
      throw std::invalid_argument(
          "einsum subscript count differs from tensor rank");
    for (auto [label, axis] : llvm::zip_equal(labels, axes)) {
      if (!llvm::isAlpha(label))
        throw std::invalid_argument("einsum subscripts must be letters");
      auto [it, inserted] = extents.try_emplace(label, axis.size());
      if (!inserted && it->second != axis.size())
        throw std::invalid_argument(
            std::string("inconsistent extents for einsum label '") + label +
            "'");
    }
  }

  std::vector<llvm::BitVector> masks;
  masks.reserve(outputLabels.size());
  for (char label : outputLabels) {
    auto it = extents.find(label);
    if (it == extents.end())
      throw std::invalid_argument(std::string("unbound einsum output label '") +
                                  label + "'");
    auto &mask = masks.emplace_back(it->second, true);
    for (auto [labels, input] : llvm::zip_equal(inputLabels, inputs)) {
      // Adlet takes the first occurrence of a free label in each operand.
      size_t axis = labels.find(label);
      if (axis != llvm::StringRef::npos)
        mask &= input.get().getMasks()[axis];
    }
  }
  return refineOutput(std::move(masks), initialOutput);
}

Tensor propagateAdd(llvm::ArrayRef<TensorRef> inputs,
                    const Tensor *initialOutput) {
  if (inputs.empty() && !initialOutput)
    throw std::invalid_argument("an empty sum needs an initial output shape");

  const Tensor &model = initialOutput ? *initialOutput : inputs.front().get();
  std::vector<llvm::BitVector> masks;
  masks.reserve(model.getMasks().size());
  for (const auto &axis : model.getMasks())
    masks.emplace_back(axis.size());

  for (const Tensor &input : inputs) {
    checkSameShape(masks, input.getMasks());
    for (auto [mask, axis] : llvm::zip_equal(masks, input.getMasks()))
      mask |= axis;
  }
  return refineOutput(std::move(masks), initialOutput);
}

} // namespace spruce
