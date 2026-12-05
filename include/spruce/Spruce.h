#pragma once

#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"
#include "spruce/CodegenHost.h"
#include "spruce/CodegenPTX.h"
#include "spruce/CodegenTiles.h"
#include "spruce/Kernel.h"
#include "spruce/Timing.h"

namespace spruce {

/// Initializes LLVM for host and NVPTX code generation.
void init();

} // namespace spruce
