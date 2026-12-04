#pragma once

#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"
#include "spruce/Codegen.h"
#include "spruce/Kernel.h"
#include "spruce/Timing.h"

namespace spruce {

/// Initializes LLVM for host and device code generation.
void init();

} // namespace spruce
