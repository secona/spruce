#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Dialect/Spruce/Transforms/Passes.h"

namespace mlir::spruce {
#define GEN_PASS_DEF_SPRUCEANNOTATESPARSITY
#include "spruce/Dialect/Spruce/Transforms/Passes.h.inc"

namespace {

struct SpruceAnnotateSparsity
    : impl::SpruceAnnotateSparsityBase<SpruceAnnotateSparsity> {
  using Base::Base;

  void runOnOperation() override {}
};

} // namespace
} // namespace mlir::spruce
