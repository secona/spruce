#pragma once

#include "spruce/Einsum.h"
#include "llvm/ADT/ArrayRef.h"

namespace spruce {

struct TileSizes {
  int defaultSize = 8;
  /// Tile extent for a specific einsum label across all operands.
  std::map<char, int> overrides = {};
};

using TileCoordinate = llvm::SmallVector<int, 4>;

class TileSelection {
  friend class SparsityPropagation;
  friend class TileLayout;

  /// Dimension shape, NOT tile shape.
  std::vector<int> shape;

  /// Tile shape, NOT dimension shape.
  std::vector<int> tileShape;

  /// Stores how many elements per tile.
  size_t tileElements = 1;

  /// Grid coordinates in lexicographic order, one per packed tile.
  std::vector<TileCoordinate> tiles;

  TileSelection(const Einsum &einsum, llvm::StringRef labels,
                const TileSizes &sizes);

public:
  const auto &getShape() const { return shape; }
  const auto &getTileShape() const { return tileShape; }
  const auto &getTiles() const { return tiles; }
  size_t getTileElements() const { return tileElements; }

  /// How many elements after packing.
  size_t getPackedElements() const;

  /// Pack whole tiles in grid order, with row-major values and zero padding.
  std::vector<__half> pack(const Tensor &tensor) const;

  /// Restore a row-major tensor with zeros outside the selected tiles.
  std::vector<__half> unpack(llvm::ArrayRef<__half> packed) const;
};

/// Structural sparsity for a single einsum on the supplied operand values.
/// Recompute the selection when the operands change.
class SparsityPropagation {
public:
  std::vector<TileSelection> inputs;
  TileSelection output;

  SparsityPropagation(const Einsum &einsum, llvm::ArrayRef<Tensor> operands,
                      const TileSizes &sizes = {});
};

} // namespace spruce
