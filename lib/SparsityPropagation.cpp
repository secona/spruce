#include "spruce/SparsityPropagation.h"
#include "cuda_tile/Dialect/CudaTile/IR/Types.h"
#include "graph.hpp"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <limits>
#include <set>

namespace spruce {

namespace {

using Coordinates = taco::TensorBase::const_iterator<int, float>::Coordinates;

TileCoordinate tileAt(const Coordinates &coord, llvm::ArrayRef<int> tileShape) {
  TileCoordinate tile;
  for (size_t i = 0; i < tileShape.size(); ++i)
    tile.push_back(coord[i] / tileShape[i]);
  return tile;
}

/// The temporary Adlet tensor holds only axis masks. The values stay in TACO.
class OperandSupport {
  const Tensor &tensor;
  llvm::SmallVector<std::pair<size_t, size_t>> repeatedAxes;

  bool onDiagonal(const Coordinates &coord) const {
    for (auto [first, second] : repeatedAxes)
      if (coord[first] != coord[second])
        return false;
    return true;
  }

  template <typename Fn> void visitNonzeros(Fn visit) const {
    for (const auto &[coord, value] : tensor.getData()) {
      if (value != 0.0f && onDiagonal(coord))
        visit(coord);
    }
  }

public:
  TensorPtr masks;

  OperandSupport(const Tensor &tensor, llvm::StringRef labels)
      : tensor(tensor),
        masks(std::make_shared<::Tensor>(
            tensor.getSizes(), std::vector<SparsityVector>(labels.size()),
            tensor.getName().str())) {
    for (size_t axis = 0; axis < labels.size(); ++axis) {
      size_t first = labels.find(labels[axis]);
      if (first != axis)
        repeatedAxes.emplace_back(first, axis);
    }
    visitNonzeros([&](const Coordinates &coord) {
      for (size_t axis = 0; axis < labels.size(); ++axis)
        masks->sparsities[axis].set(coord[axis]);
    });
  }

  std::vector<TileCoordinate> selectTiles(llvm::ArrayRef<int> tileShape) {
    std::set<TileCoordinate> tiles;
    std::vector<SparsityVector> surviving(tileShape.size());
    visitNonzeros([&](const Coordinates &coord) {
      for (size_t i = 0; i < tileShape.size(); ++i)
        if (!masks->sparsities[i].test(coord[i]))
          return;

      tiles.insert(tileAt(coord, tileShape));
      for (size_t i = 0; i < tileShape.size(); ++i)
        surviving[i].set(coord[i]);
    });
    masks->sparsities = std::move(surviving);
    return {tiles.begin(), tiles.end()};
  }
};

/// Enumerate the Cartesian product of active output tile indices.
void selectOutputTiles(const ::Tensor &output, llvm::ArrayRef<int> tileShape,
                       std::vector<TileCoordinate> &tiles) {
  tiles.emplace_back(); // A scalar has one tile with an empty coordinate.
  for (size_t axis = 0; axis < tileShape.size(); ++axis) {
    std::vector<int> active;
    for (int i = 0; i < output.sizes[axis]; ++i) {
      if (!output.sparsities[axis].test(i))
        continue;
      int tile = i / tileShape[axis];
      if (active.empty() || active.back() != tile)
        active.push_back(tile);
    }
    std::vector<TileCoordinate> next;
    for (auto &prefix : tiles) {
      for (int index : active) {
        next.push_back(prefix);
        next.back().push_back(index);
      }
    }
    tiles = std::move(next);
  }
}

/// Wrapper around Adlet's sparsity propagation analysis.
class AnalysisGraph {
  std::shared_ptr<::Einsum> op;

public:
  std::vector<OperandSupport> inputs;

  AnalysisGraph(const Einsum &einsum, llvm::ArrayRef<Tensor> operands,
                const std::vector<int> &outShape) {
    std::vector<TensorPtr> masks;
    for (size_t i = 0; i < operands.size(); ++i) {
      inputs.emplace_back(operands[i], einsum.ins[i]);
      masks.push_back(inputs.back().masks);
    }
    auto result = std::make_shared<::Tensor>(outShape);

    auto expression = llvm::join(einsum.ins, ",") + "->" + einsum.out;
    op = std::make_shared<::Einsum>(masks, result, expression);
  }

  /// Perform sparsity propagation by Adlet.
  void propagate() {
    llvm::scope_exit disconnect([&] {
      // Adlet connects tensors and operations with shared pointers in both
      // directions.
      for (auto &input : op->inputs)
        input->inputOps.clear();
      op->output->outputOp.reset();
    });

    auto graph = Graph::build_graph(op->inputs, op->output, {op});
    graph.run_propagation();
  }

  void selectOutput(llvm::ArrayRef<int> tileShape,
                    std::vector<TileCoordinate> &tiles) {
    op->propagate(FORWARD);
    selectOutputTiles(*op->output, tileShape, tiles);
  }
};

/// In CUDA Tile IR, only power-of-two tile dimensions are supported.
///
/// https://docs.nvidia.com/cuda/tile-ir/13.5/sections/types.html
void verifyTileSize(int size) {
  if (size <= 0 || !llvm::isPowerOf2_64(size))
    throw std::invalid_argument("tile sizes must be positive powers of two");
}

} // namespace

// -----------------------------------------------------------------------------
// TileSelection
// -----------------------------------------------------------------------------

TileSelection::TileSelection(const Einsum &einsum, llvm::StringRef labels,
                             const TileSizes &sizes) {
  for (char label : labels) {
    int extent = einsum.extents.at(label);
    if (extent < 0 || extent > MAX_SIZE)
      throw std::invalid_argument("tensor extent outside Adlet mask capacity");

    auto it = sizes.overrides.find(label);

    int size = it == sizes.overrides.end() ? sizes.defaultSize : it->second;
    verifyTileSize(size);

    if (tileElements > size_t(mlir::cuda_tile::maxTileNumElements) / size)
      throw std::invalid_argument("tile exceeds CUDA Tile element limit");

    shape.push_back(extent);
    tileShape.push_back(size);
    tileElements *= size;
  }
}

size_t TileSelection::getPackedElements() const {
  if (tiles.size() > std::vector<__half>().max_size() / tileElements)
    throw std::overflow_error("packed tile buffer is too large");
  return tiles.size() * tileElements;
}

std::vector<__half> TileSelection::pack(const Tensor &tensor) const {
  if (tensor.getSizes() != shape)
    throw std::invalid_argument("tile selection and tensor shapes differ");

  std::vector<__half> packed(getPackedElements(), __float2half(0.0f));

  if (packed.empty())
    return packed;

  for (const auto &[coord, value] : tensor.getData()) {
    if (value == 0.0f && !std::signbit(value))
      continue;

    auto tile = tileAt(coord, tileShape);

    auto it = llvm::lower_bound(tiles, tile);
    if (it == tiles.end() || *it != tile)
      continue;

    size_t offset = (it - tiles.begin()) * tileElements;
    size_t local = 0;
    for (size_t i = 0; i < shape.size(); ++i)
      local = local * tileShape[i] + coord[i] % tileShape[i];

    packed[offset + local] = __float2half(value);
  }

  return packed;
}

std::vector<__half> TileSelection::unpack(llvm::ArrayRef<__half> packed) const {
  if (packed.size() != getPackedElements())
    throw std::invalid_argument("packed tile buffer size mismatch");
  if (llvm::is_contained(shape, 0))
    return {};

  size_t elements = 1;
  for (int extent : shape) {
    if (elements > std::numeric_limits<size_t>::max() / extent)
      throw std::overflow_error("dense output is too large");
    elements *= extent;
  }
  std::vector<__half> dense(elements, __float2half(0.0f));

  for (const auto &[slot, tile] : llvm::enumerate(tiles)) {
    for (size_t i = 0; i < tileElements; ++i) {
      size_t local = i;
      size_t offset = 0;
      size_t stride = 1;
      bool inBounds = true;
      for (size_t axis = shape.size(); axis-- > 0;) {
        size_t coord =
            size_t(tile[axis]) * tileShape[axis] + local % tileShape[axis];
        if (coord >= size_t(shape[axis])) {
          inBounds = false;
          break;
        }
        offset += coord * stride;
        stride *= shape[axis];
        local /= tileShape[axis];
      }
      if (inBounds)
        dense[offset] = packed[slot * tileElements + i];
    }
  }
  return dense;
}

// -----------------------------------------------------------------------------
// SparsityPropagation
// -----------------------------------------------------------------------------

SparsityPropagation::SparsityPropagation(const Einsum &einsum,
                                         llvm::ArrayRef<Tensor> operands,
                                         const TileSizes &sizes)
    : output(einsum, einsum.out, sizes) {
  // ---------------------------------------------------------------------------
  // Verification step
  // ---------------------------------------------------------------------------

  // Verify TileSizes.
  verifyTileSize(sizes.defaultSize);
  for (auto [label, size] : sizes.overrides) {
    if (!einsum.extents.count(label))
      throw std::invalid_argument("unknown tile size label");
    verifyTileSize(size);
  }

  // Verify operands and einsum operands match.
  if (operands.size() != einsum.ins.size())
    throw std::invalid_argument("analysis operand count differs from einsum");

  // ---------------------------------------------------------------------------
  // Analysis preparation step
  // ---------------------------------------------------------------------------

  for (auto [i, labels, shape] : einsum.operands()) {
    if (llvm::ArrayRef<int>(operands[i].getSizes()) !=
        llvm::ArrayRef<int>(shape))
      throw std::invalid_argument("analysis operand shape differs from einsum");
    inputs.push_back(TileSelection(einsum, labels, sizes));
  }

  // No need for analysis.
  if (einsum.isEmptySum() || llvm::is_contained(einsum.outSizes, 0))
    return;

  // ---------------------------------------------------------------------------
  // Actual analysis
  // ---------------------------------------------------------------------------

  // Propagate.
  AnalysisGraph graph(einsum, operands, output.shape);
  graph.propagate();

  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i].tiles = graph.inputs[i].selectTiles(inputs[i].tileShape);
    if (inputs[i].tiles.empty())
      break;
  }

  // A reduction can remove the last contributing value from an output slice.
  if (llvm::all_of(inputs, [](const TileSelection &input) {
        return !input.getTiles().empty();
      }))
    graph.selectOutput(output.tileShape, output.tiles);

  if (output.tiles.empty())
    for (auto &input : inputs)
      input.tiles.clear();
}

} // namespace spruce
