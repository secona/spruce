#include "../common/CommonSupport.h"
#include "spruce/CodegenTiles.h"
#include "spruce/Einsum.h"
#include "llvm/Support/MathExtras.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace spruce;

namespace {

void multiply(size_t &count, size_t factor) {
  if (factor && count > std::numeric_limits<size_t>::max() / factor)
    throw std::overflow_error("dense tile count exceeds size_t");
  count *= factor;
}

size_t tileExtent(int extent, int width) {
  return llvm::divideCeil(size_t(extent), size_t(width));
}

size_t denseTiles(const TileSelection &selection) {
  size_t count = 1;
  for (auto [extent, width] :
       llvm::zip_equal(selection.getShape(), selection.getTileShape()))
    multiply(count, tileExtent(extent, width));
  return count;
}

void printCSVField(llvm::StringRef value) {
  std::cout << '"';
  for (char character : value) {
    if (character == '"')
      std::cout << '"';
    std::cout << character;
  }
  std::cout << '"';
}

void printCSVRow(const char *op, const char *name, int width,
                 llvm::StringRef expression, const char *kind,
                 llvm::StringRef labels, llvm::ArrayRef<int> dimensions,
                 size_t dense, size_t kept) {
  printCSVField(op);
  std::cout << ',';
  printCSVField(name);
  std::cout << ',' << width << ',';
  printCSVField(expression);
  std::cout << ',' << kind << ',';
  printCSVField(labels);
  std::cout << ',';
  for (auto [i, extent] : llvm::enumerate(dimensions)) {
    if (i)
      std::cout << 'x';
    std::cout << extent;
  }
  std::cout << ',' << dense << ',' << kept << ',' << dense - kept << ',';
  if (dense)
    std::cout << 100.0 * (dense - kept) / dense;
  std::cout << '\n';
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "Usage: spruce-tile-count op name tile_size einsum operands...\n";
    return EXIT_FAILURE;
  }
  const char *op = argv[1];
  const char *name = argv[2];
  TileSizes sizes{std::atoi(argv[3])};
  llvm::StringRef expression(argv[4]);

  // -- Get input dimensions
  auto labels = Einsum::parseInputLabels(expression);
  if (static_cast<size_t>(argc - 5) != labels.size()) {
    std::cerr << "Expected one operand per einsum input\n";
    return EXIT_FAILURE;
  }

  std::map<char, int> extents;
  std::vector<Tensor> inputs;
  std::vector<int> denseSizes(labels.size());

  for (auto [i, axes] : llvm::enumerate(labels)) {
    // -- Make a new input
    const char *arg = argv[i + 5];
    inputs.emplace_back("input" + std::to_string(i));

    // -- If it isn't a file
    if (!std::filesystem::path(arg).has_extension()) {
      denseSizes[i] = std::atoi(arg);
      continue;
    }

    // -- Read the file
    inputs[i].read(arg);
    for (auto [label, extent] : llvm::zip_equal(axes, inputs[i].getSizes()))
      extents.emplace(label, extent);
  }

  // -- Generate the dense
  for (auto [i, axes] : llvm::enumerate(labels)) {
    if (!denseSizes[i])
      continue;

    std::vector<int> shape;
    for (char label : axes)
      shape.push_back(extents.try_emplace(label, denseSizes[i]).first->second);

    // -- Actually fill the tensor densely
    inputs[i] = Tensor(inputs[i].getName().str(), shape);
    auto data = inputs[i].getData();
    eval::fillDense(data);
  }

  Einsum einsum(expression.str(), inputs);

  // -- Generate the tile layout
  TileLayout layout(einsum, SparsityPropagation(einsum, inputs, sizes));
  const size_t outputTiles = layout.getOutputTileCount();

  size_t denseWork = denseTiles(layout.spa.output);
  size_t keptWork = 0;

  if (outputTiles) {
    const size_t stride = einsum.ins.size() + einsum.reductionIndices.size();
    keptWork = (layout.schedule[outputTiles] - layout.schedule.front()) / stride;
  }

  if (einsum.hasReduction()) {
    for (char label : llvm::drop_end(einsum.reductionIndices))
      multiply(denseWork, einsum.extents.at(label));
    const int innerExtent = einsum.extents.at(einsum.reductionIndices.back());
    multiply(denseWork, tileExtent(innerExtent, sizes.defaultSize));
  }

  // -- Print results
  std::string workLabels = einsum.out;
  auto workDimensions = einsum.outSizes;
  for (char label : einsum.reductionIndices) {
    workLabels.push_back(label);
    workDimensions.push_back(einsum.extents.at(label));
  }

  printCSVRow(op, name, sizes.defaultSize, expression, "work", workLabels,
              workDimensions, denseWork, keptWork);
  for (auto [i, selection] : llvm::enumerate(layout.spa.inputs))
    printCSVRow(op, name, sizes.defaultSize, expression, "input", labels[i],
                selection.getShape(), denseTiles(selection), selection.getTiles().size());
  printCSVRow(op, name, sizes.defaultSize, expression, "output", einsum.out,
              layout.spa.output.getShape(), denseTiles(layout.spa.output), outputTiles);
}
