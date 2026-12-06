#pragma once

#include "spruce/CUDA.h"
#include "spruce/CodegenPTX.h"
#include "spruce/CodegenTiles.h"
#include "spruce/Einsum.h"
#include "spruce/Kernel.h"
#include "spruce/SparsityPropagation.h"
#include "spruce/TileTransfer.h"
#include "spruce/Timing.h"

namespace spruce {

/// Initializes LLVM for host and NVPTX code generation.
void init();

} // namespace spruce
