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
  std::unique_ptr<llvm::orc::LLJIT> jit;

public:
  using LaunchFn = int (*)(void *, void *, std::uint32_t, std::uint32_t,
                           std::uint64_t);

  CodegenHost(std::unique_ptr<llvm::orc::LLJIT> jit) : jit(std::move(jit)) {}

  LaunchFn genLaunchFn();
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
  std::unique_ptr<llvm::LLVMContext> ctx;
  std::unique_ptr<llvm::Module> module;
  std::unique_ptr<llvm::TargetMachine> machine;
  const llvm::Target *target;
  std::unique_ptr<llvm::IRBuilder<>> b;

  void genKernelFn();

public:
  CodegenDevice(CodegenDeviceOptions opt = {});

  std::string emitPTX();
};

} // namespace spruce
