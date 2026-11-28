#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "spruce/Dialect/Spruce/IR/SpruceAttributes.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Dialect/Spruce/Transforms/Passes.h"

#include <algorithm>
#include <iterator>

namespace mlir::spruce {
#define GEN_PASS_DEF_SPRUCEANNOTATESPARSITY
#include "spruce/Dialect/Spruce/Transforms/Passes.h.inc"

namespace {

using SparsityMap = llvm::StringMap<llvm::SmallVector<int64_t>>;

SparsityMap getSparsityMap(std::vector<std::string> entries) {
  SparsityMap map;

  for (const auto &entry : entries) {
    auto [key, values] = llvm::StringRef(entry).split("=");

    values.consume_front("[");
    values.consume_back("]");

    llvm::SmallVector<llvm::StringRef> els;
    values.split(els, ',');

    llvm::SmallVector<int64_t> numbers;
    std::transform(els.begin(), els.end(), std::back_inserter(numbers),
                   [](auto el) {
                     int64_t number;
                     el.trim().getAsInteger(10, number);
                     return number;
                   });

    map[key] = numbers;
  }

  return map;
}

struct LinalgGenericPattern : OpRewritePattern<linalg::GenericOp> {
  LinalgGenericPattern(MLIRContext *ctx, SparsityMap map)
      : OpRewritePattern{ctx}, sparsityMap(map) {};

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    auto bindAttr = op->getAttrOfType<StringAttr>("spruce.bind");
    if (!bindAttr || bindAttr.getValue() != "out")
      return failure();

    if (!sparsityMap.contains("out"))
      return failure();

    auto dimMask = DimMaskAttr::get(
        getContext(), 16,
        mlir::DenseI64ArrayAttr::get(getContext(), sparsityMap.at("out")));
    Attribute sparsityAttr = SparsityAttr::get(getContext(), {dimMask});

    op->setAttr("spruce.sparsity", sparsityAttr);
    op->removeAttr("spruce.bind");

    return success();
  }

private:
  SparsityMap sparsityMap;
};

struct SpruceAnnotateSparsity
    : impl::SpruceAnnotateSparsityBase<SpruceAnnotateSparsity> {
  using Base::Base;

  void runOnOperation() override {
    SparsityMap sparsityMap = getSparsityMap(sparsity);

    RewritePatternSet patterns(&getContext());
    patterns.add<LinalgGenericPattern>(&getContext(), sparsityMap);

    if (applyPatternsGreedily(getOperation(), std::move(patterns)).failed())
      return signalPassFailure();
  }
};

} // namespace
} // namespace mlir::spruce
