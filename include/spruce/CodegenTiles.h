#pragma once

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "spruce/Einsum.h"
#include "spruce/SparsityPropagation.h"

#include <cstddef>
#include <cstdint>
#include <mlir/IR/OwningOpRef.h>
#include <string>

namespace spruce {

namespace ct = mlir::cuda_tile;

/// Coordinates and buffer order for a kernel using packed tiles.
class TileLayout {
public:
  TileLayout(const Einsum &einsum, SparsityPropagation spa);

  SparsityPropagation spa;
  /// Output work offsets, partial edge extents, and contributing input slots.
  std::vector<int64_t> schedule;
  /// Offset of the per-tile extents for each partial output axis.
  llvm::SmallVector<int64_t> edgeOffsets;

  unsigned getGridSize() const;
  size_t getOutputTileCount() const { return spa.output.getTiles().size(); }
};

class CodegenTiles {
  mlir::MLIRContext context;
  mlir::OpBuilder b;
  mlir::OwningOpRef<ct::ModuleOp> module;

  const Einsum &einsum;
  const TileLayout &layout;

  /// Generates a cuda_tile.module op.
  void genModule();

  void buildEinsum(mlir::Location loc, mlir::Block *args);

public:
  CodegenTiles(const Einsum &einsum, const TileLayout &layout);

  inline static const std::string entryName = "add";
  inline static const std::string moduleName = "spruce_device";

  /// For a nonempty output, the entry takes packed input pointers in expression
  /// order, then the packed output and the i64 schedule pointer.
  std::string emitBytecode();

  /// Prints the generated CUDA Tile IR into stdout.
  void printTileIR();

  std::size_t getOutputBytesize();
};

} // namespace spruce
