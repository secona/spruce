#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include <cstdint>
#include <memory>

namespace spruce {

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

} // namespace spruce
