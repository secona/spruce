#pragma once

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"

#include <memory>
#include <string>

namespace spruce {

struct CodegenDeviceOptions {
  /// Target triple.
  std::string triple = "nvptx64-nvidia-cuda";
  /// Compute capability.
  std::string cc = "sm_86";
  /// PTX ISA version.
  std::string ptx = "+ptx71";
};

class CodegenPTX {
  std::unique_ptr<llvm::TargetMachine> machine;
  const llvm::Target *target;

  std::unique_ptr<llvm::LLVMContext> ctx;
  std::unique_ptr<llvm::Module> module;
  std::unique_ptr<llvm::IRBuilder<>> b;

  llvm::Function *genKernelSignature();
  void genKernelFn(int m, int n, int k);

public:
  CodegenPTX(CodegenDeviceOptions opt = {});

  /// Emit a single-warp FP16 matmul for row-major A[m,k] and C[m,n]
  /// and column-major B[k,n]. The kernel takes pointers to A, B, and C.
  std::string emitPTX(int m = 16, int n = 8, int k = 8);
};

} // namespace spruce
