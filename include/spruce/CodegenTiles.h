#pragma once

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "spruce/Einsum.h"

#include <cstddef>
#include <mlir/IR/OwningOpRef.h>
#include <string>

namespace spruce {

namespace ct = mlir::cuda_tile;

struct CodegenDeviceOptions {
  /// Target triple.
  std::string triple = "nvptx64-nvidia-cuda";
  /// Compute capability.
  std::string cc = "sm_86";
  /// PTX ISA version.
  std::string ptx = "+ptx71";
};

class CodegenTiles {
  mlir::MLIRContext context;
  mlir::OpBuilder b;
  mlir::OwningOpRef<ct::ModuleOp> module;

  const Einsum &einsum;

  /// Partitions tensor into a MakePartitionViewOp.
  [[nodiscard]] ct::MakePartitionViewOp
  partition(mlir::Location loc, mlir::Value tensor,
            llvm::ArrayRef<int64_t> shape, llvm::ArrayRef<int64_t> strides,
            llvm::ArrayRef<int32_t> tileShape);

  /// Creates a ConstantOp with value of `value`.
  [[nodiscard]] mlir::Value emitIndex(mlir::Location loc, int64_t value);

  struct TileConfig {
    char dim;
    int32_t width;
  };

  [[nodiscard]] TileConfig selectTileConfig();

  /// Generates a cuda_tile.module op.
  void genModule();

  void buildEinsum(mlir::Location loc, mlir::Block *args);

public:
  CodegenTiles(const Einsum &einsum, CodegenDeviceOptions opt = {});

  inline static const std::string entryName = "add";
  inline static const std::string moduleName = "spruce_device";

  /// One f16 pointer per input in expression order, followed by the output.
  /// Buffers are dense row-major, except a rank-2 second input is column-major
  /// to match Kernel::run().
  std::string emitBytecode();

  /// Prints the generated CUDA Tile IR into stdout.
  void printTileIR();

  std::size_t getOutputBytesize();
};

} // namespace spruce
