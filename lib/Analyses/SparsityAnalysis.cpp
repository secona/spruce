#include "spruce/Analyses/SparsityAnalysis.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace spruce {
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

Tensor runSparsityPropagation(llvm::StringRef einsum,
                              const std::vector<Tensor> &ins) {
  std::vector<std::shared_ptr<::Tensor>> inputs(ins.size());
  std::transform(ins.begin(), ins.end(), inputs.begin(), [](const Tensor &t) {
    return std::make_shared<::Tensor>(
        t.getSizes().vec(), t.getSparsities().vec(), t.getName().str());
  });

  if (inputs.size() != 2 || inputs[0]->sizes.size() != 2 ||
      inputs[1]->sizes.size() != 2)
    throw std::runtime_error("SpGEMM requires two matrices");
  if (inputs[0]->sizes[1] != inputs[1]->sizes[0])
    throw std::runtime_error(
        "SpGEMM input matrices have incompatible inner dimensions");

  int rows = inputs[0]->sizes[0];
  int cols = inputs[1]->sizes[1];

  auto out = std::make_shared<::Tensor>(std::vector<int>{rows, cols}, "out");

  auto op = std::make_shared<::Einsum>(inputs, out, einsum.str());

  auto graph = ::Graph::build_graph(inputs, out, {op});
  graph.run_propagation();
  graph.print();

  return Tensor(out);
}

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
