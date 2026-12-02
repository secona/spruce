#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"

#include <cstdint>
#include <memory>

namespace spruce {

/// Initializes LLVM.
void initializeCodegen();

class Codegen {
  std::unique_ptr<llvm::orc::LLJIT> jit;

public:
  using LaunchFn = int (*)(void *, void *, std::uint32_t, std::uint32_t,
                           std::uint64_t);

  Codegen(std::unique_ptr<llvm::orc::LLJIT> jit) : jit(std::move(jit)) {}

  LaunchFn codegenHost();
  std::string codegenDevice();
};

} // namespace spruce
