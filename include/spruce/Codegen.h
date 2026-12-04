#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetMachine.h"

#include <cstdint>
#include <memory>

namespace spruce {

/// Initializes LLVM.
void initializeCodegen();

class CodegenHost {
public:
  using LaunchFn = int (*)(void *, void *, std::uint32_t, std::uint32_t,
                           std::uint64_t);

private:
  llvm::orc::LLJIT &jit;
  LaunchFn launcher = nullptr;

  std::unique_ptr<llvm::LLVMContext> ctx;
  std::unique_ptr<llvm::Module> module;
  std::unique_ptr<llvm::IRBuilder<>> b;

  void genLaunchFn();

public:
  CodegenHost(llvm::orc::LLJIT &hostJit);

  LaunchFn emitLaunchFn();
};

struct CodegenDeviceOptions {
  /// Target triple.
  std::string triple = "nvptx64-nvidia-cuda";
  /// Compute capability.
  std::string cc = "sm_86";
  /// PTX ISA version.
  std::string ptx = "+ptx71";
};

class CodegenDevice {
  std::unique_ptr<llvm::TargetMachine> machine;
  const llvm::Target *target;

  std::unique_ptr<llvm::LLVMContext> ctx;
  std::unique_ptr<llvm::Module> module;
  std::unique_ptr<llvm::IRBuilder<>> b;

  void genKernelFn(int m, int n, int k);

public:
  CodegenDevice(CodegenDeviceOptions opt = {});

  /// Emit a single-warp FP16 matmul for row-major A[m,k] and C[m,n]
  /// and column-major B[k,n]. The kernel takes pointers to A, B, and C.
  std::string emitPTX(int m = 16, int n = 8, int k = 8);
};

} // namespace spruce
