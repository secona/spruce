#pragma once

#include "llvm/ExecutionEngine/Orc/LLJIT.h"

#include <memory>

namespace spruce {

/// Initializes LLVM.
void initializeCodegen();

using Fn = int(*)(int, int);

Fn codegenHost(std::unique_ptr<llvm::orc::LLJIT> &);

} // namespace spruce
