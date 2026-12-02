#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"

#include <cstdint>
#include <memory>

namespace spruce {

/// Initializes LLVM.
void initializeCodegen();

std::string codegenDevice();

class Codegen {
  std::unique_ptr<llvm::orc::LLJIT> jit;

public:
  using LaunchFn = int (*)(void *, void *, int, int, std::uint64_t);

  Codegen(std::unique_ptr<llvm::orc::LLJIT> jit) : jit(std::move(jit)) {}

  LaunchFn codegenHost();
};

} // namespace spruce
