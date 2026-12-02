#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"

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

class CodegenDevice {
  std::unique_ptr<llvm::LLVMContext> ctx;
  std::unique_ptr<llvm::Module> module;
  std::unique_ptr<llvm::IRBuilder<>> b;

public:
  CodegenDevice() {
    ctx = std::make_unique<llvm::LLVMContext>();
    module = std::make_unique<llvm::Module>("spruce_host", *ctx);
    b = std::make_unique<llvm::IRBuilder<>>(*ctx);
  }

  std::string emitPTX();
};

} // namespace spruce
