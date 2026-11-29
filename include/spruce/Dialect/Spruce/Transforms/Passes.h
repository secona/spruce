#ifndef SPRUCE_DIALECT_SPRUCE_TRANSFORMS_PASSES_H
#define SPRUCE_DIALECT_SPRUCE_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ArrayRef.h"

#include <memory>

class Tensor;

namespace spruce {
struct InputTensor;
} // namespace spruce

namespace mlir::spruce {

std::unique_ptr<Pass> createAttachSparsityPass(
    llvm::ArrayRef<::spruce::InputTensor> inputs,
    std::shared_ptr<const ::Tensor> out);

#define GEN_PASS_DECL
#include "spruce/Dialect/Spruce/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "spruce/Dialect/Spruce/Transforms/Passes.h.inc"
} // namespace mlir::spruce

#endif
