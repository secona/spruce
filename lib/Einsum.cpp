#include "spruce/Einsum.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include <map>
#include <stdexcept>
#include <utility>

namespace spruce {

llvm::SmallVector<llvm::StringRef>
Einsum::parseInputLabels(llvm::StringRef expression) {
  auto arrow = expression.find("->");
  if (arrow == llvm::StringRef::npos)
    throw std::invalid_argument("einsum requires an explicit output");

  llvm::SmallVector<llvm::StringRef> operands;
  expression.take_front(arrow).split(operands, ',');
  for (auto &labels : operands)
    labels = labels.trim();
  return operands;
}

Einsum::Einsum(std::string expression, std::vector<Tensor> inputs)
    : einsum(std::move(expression)) {
  llvm::StringRef ref(einsum);
  auto operands = parseInputLabels(ref);
  if (operands.size() != inputs.size())
    throw std::invalid_argument(
        "einsum operand count differs from input count");

  for (size_t i = 0; i < inputs.size(); ++i) {
    auto labels = operands[i];
    const auto &shape = inputs[i].getSizes();
    if (labels.size() != shape.size())
      throw std::invalid_argument(
          "einsum label count differs from tensor rank");

    for (size_t axis = 0; axis < shape.size(); ++axis) {
      auto [it, inserted] = extents.emplace(labels[axis], shape[axis]);
      if (inserted)
        indices.push_back(labels[axis]);
      else if (it->second != shape[axis])
        throw std::invalid_argument("inconsistent extent for einsum label");
    }

    ins.push_back(labels.str());
    insSizes.emplace_back(shape.begin(), shape.end());
  }

  out = ref.drop_front(ref.find("->") + 2).trim().str();
  for (size_t axis = 0; axis < out.size(); ++axis) {
    auto it = extents.find(out[axis]);
    if (it == extents.end())
      throw std::invalid_argument("unknown einsum output label");
    if (out.find(out[axis]) != axis)
      throw std::invalid_argument("repeated einsum output label");
    parallelIndices.push_back(out[axis]);
    outSizes.push_back(it->second);
  }

  for (char label : indices) {
    if (out.find(label) == std::string::npos)
      reductionIndices.push_back(label);
  }
}

} // namespace spruce
