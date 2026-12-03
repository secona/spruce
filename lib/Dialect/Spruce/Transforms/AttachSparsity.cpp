#include "spruce/Dialect/Spruce/Transforms/Passes.h"
#include "spruce/Dialect/Spruce/IR/SpruceAttributes.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Tensor.h"
#include "spruce/Utils/SparsityBitset.h"

#include "adlet/tensor.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>
#include <vector>

namespace mlir::spruce {
namespace {

constexpr llvm::StringLiteral bindAttrName = "spruce.bind";

RankedTensorType encodedType(Type type, const ::Tensor &tensor) {
  auto ranked = dyn_cast<RankedTensorType>(type);
  if (!ranked || ranked.getShape().size() != tensor.sizes.size() ||
      tensor.sizes.size() != tensor.sparsities.size())
    return {};

  auto *ctx = type.getContext();
  llvm::SmallVector<int64_t> shape(tensor.sizes.begin(), tensor.sizes.end());
  llvm::SmallVector<DimMaskAttr> dims;
  for (auto [extent, mask] : llvm::zip_equal(tensor.sizes, tensor.sparsities)) {
    if (extent < 0 || static_cast<uint64_t>(extent) > mask.size())
      return {};
    auto words = ::spruce::chunkBitsToWordsArray(mask, extent);
    dims.push_back(
        DimMaskAttr::get(ctx, extent, DenseI64ArrayAttr::get(ctx, words)));
  }

  return RankedTensorType::Builder(ranked)
      .setShape(shape)
      .setEncoding(SparsityAttr::get(ctx, dims));
}

LogicalResult attachSparsity(ModuleOp module,
                             llvm::ArrayRef<::spruce::Tensor> inputs,
                             const ::Tensor &out) {
  linalg::GenericOp target;
  WalkResult walkResult = module.walk([&](linalg::GenericOp op) {
    auto bind = op->getAttrOfType<StringAttr>(bindAttrName);
    if (!bind || bind.getValue() != "out")
      return WalkResult::advance();
    if (target) {
      op.emitOpError("multiple linalg.generic ops bind 'out'");
      return WalkResult::interrupt();
    }
    target = op;
    return WalkResult::advance();
  });
  if (walkResult.wasInterrupted())
    return failure();
  if (!target)
    return module.emitError("no linalg.generic op with bind 'out'");

  auto function = target->getParentOfType<func::FuncOp>();
  if (!function || target.getNumResults() == 0 || target.getNumDpsInits() == 0)
    return target.emitOpError("expected an output tensor inside a function");

  auto returns = function.getOps<func::ReturnOp>();
  if (returns.empty())
    return function.emitOpError("expected a return for the bound output");

  llvm::SmallVector<std::pair<BlockArgument, RankedTensorType>> inputTypes;
  for (BlockArgument arg : function.getArguments()) {
    auto bind =
        function.getArgAttrOfType<StringAttr>(arg.getArgNumber(), bindAttrName);
    if (!bind)
      continue;

    // auto input = llvm::find_if(inputs, [&](const ::spruce::Tensor &input) {
    //   return input.name == bind.getValue();
    // });
    // if (input == inputs.end() || !input->adletTensor)
    //   return function.emitOpError()
    //          << "missing SPA input tensor for binding '" << bind.getValue()
    //          << "'";
    //
    // auto type = encodedType(arg.getType(), *input->adletTensor);
    // if (!type)
    //   return function.emitOpError()
    //          << "invalid SPA tensor metadata for binding '" << bind.getValue()
    //          << "'";
    // inputTypes.emplace_back(arg, type);
  }

  auto result = target.getResult(0);
  auto outputType = encodedType(result.getType(), out);
  if (!outputType)
    return target.emitOpError("invalid SPA tensor metadata for binding 'out'");

  for (auto [arg, type] : inputTypes) {
    arg.setType(type);
    function.removeArgAttr(arg.getArgNumber(), bindAttrName);
  }

  Value dest = target.getDpsInitOperand(0)->get();
  auto fill = dest.getDefiningOp<linalg::FillOp>();
  Value empty = fill ? fill.getDpsInitOperand(0)->get() : dest;
  if (auto alloc = empty.getDefiningOp<tensor::EmptyOp>())
    alloc.getDynamicSizesMutable().clear();
  empty.setType(outputType);
  dest.setType(outputType);
  result.setType(outputType);

  function.setType(FunctionType::get(module.getContext(),
                                    function.getBody().front().getArgumentTypes(),
                                    (*returns.begin()).getOperandTypes()));
  target->removeAttr(bindAttrName);
  return success();
}

class AttachSparsityPass
    : public PassWrapper<AttachSparsityPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AttachSparsityPass)

  AttachSparsityPass(llvm::ArrayRef<::spruce::Tensor> inputs,
                     std::shared_ptr<const ::Tensor> out)
      : inputs(inputs.begin(), inputs.end()), out(std::move(out)) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<SpruceDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!out) {
      module.emitError("missing SPA output tensor");
      signalPassFailure();
      return;
    }
    if (failed(attachSparsity(module, inputs, *out)))
      signalPassFailure();
  }

private:
  std::vector<::spruce::Tensor> inputs;
  std::shared_ptr<const ::Tensor> out;
};

} // namespace

std::unique_ptr<Pass> createAttachSparsityPass(
    llvm::ArrayRef<::spruce::Tensor> inputs,
    std::shared_ptr<const ::Tensor> out) {
  return std::make_unique<AttachSparsityPass>(inputs, std::move(out));
}

} // namespace mlir::spruce
