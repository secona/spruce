#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"

#include <cstdint>
#include <memory>

namespace spruce {

/// Initializes LLVM.
void initializeCodegen();

using Fn = int(*)(void *, void *, int, int, std::uint64_t);

Fn codegenHost(std::unique_ptr<llvm::orc::LLJIT> &);
std::string codegenDevice();

} // namespace spruce
