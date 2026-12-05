#pragma once

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"

#include <cstddef>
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

  /// Matrix sizes, NOT tile sizes.
  int szM, szN, szK;

  ct::MakePartitionViewOp partition(mlir::Location loc, mlir::Value ptr,
                                    llvm::ArrayRef<int64_t> shape,
                                    llvm::ArrayRef<int64_t> strides,
                                    llvm::ArrayRef<int32_t> tileShape);

  void buildMatmul(mlir::Location loc, mlir::Block *args);

public:
  CodegenTiles(int m, int n, int k, CodegenDeviceOptions opt = {});

  inline static const std::string entryName = "add";
  inline static const std::string moduleName = "spruce_device";

  std::string emitBytecode();

  std::size_t getOutputBytesize();
};

} // namespace spruce
