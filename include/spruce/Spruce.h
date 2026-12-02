#pragma once

#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"
#include "spruce/Codegen.h"
#include "spruce/Conversions/Passes.h"
#include "spruce/Dialect/Spruce/IR/SpruceAttributes.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Dialect/Spruce/Transforms/MmaUtils.h"
#include "spruce/Dialect/Spruce/Transforms/Passes.h"
#include "spruce/Kernel.h"
#include "spruce/Pipelines/SprucePipeline.h"
#include "spruce/Timing.h"
#include "spruce/Utils/SparsityBitset.h"

namespace spruce {

/// Initializes everything needed by Spruce to JIT-compile kernels, including
/// CUDA initialization.
void init();

} // namespace spruce
