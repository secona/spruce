#pragma once

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"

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

class CodegenPTX {
  mlir::MLIRContext context;
  mlir::OpBuilder b;

  ct::MakePartitionViewOp partition(mlir::Location loc, mlir::Value ptr,
                                    llvm::ArrayRef<int64_t> shape,
                                    llvm::ArrayRef<int64_t> strides,
                                    llvm::ArrayRef<int32_t> tileShape);

  void buildMatmul(mlir::Location loc, mlir::Block *args, int m, int n, int k);

public:
  CodegenPTX(CodegenDeviceOptions opt = {});

  std::string emitBytecode(int m = 16, int n = 8, int k = 8);
};

} // namespace spruce
