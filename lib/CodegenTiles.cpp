#include "spruce/CodegenTiles.h"

#include "cuda_tile/Bytecode/Writer/BytecodeWriter.h"
#include "cuda_tile/Dialect/CudaTile/IR/Dialect.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <map>
#include <numeric>
#include <stdexcept>

namespace spruce {

using namespace mlir;

// -----------------------------------------------------------------------------
// CodegenTiles
// -----------------------------------------------------------------------------

CodegenTiles::CodegenTiles(const Einsum &einsum, CodegenDeviceOptions opt)
    : b(&context), einsum(einsum) {
  context.getOrLoadDialect<ct::CudaTileDialect>();
}

ct::MakePartitionViewOp CodegenTiles::partition(Location loc, Value ptr,
                                                ArrayRef<int64_t> shape,
                                                ArrayRef<int64_t> strides,
                                                ArrayRef<int32_t> tileShape) {
  // Create tensor view
  auto tensorViewT =
      ct::TensorViewType::get(b.getContext(), b.getF16Type(), shape, strides);
  auto tensorView = ct::MakeTensorViewOp::create(
      b, loc, tensorViewT, /*base=*/ptr,
      /*dynamicShape=*/ValueRange{}, /*dynamicStrides=*/ValueRange{});

  // Pad out-of-bounds values with zeros.
  auto paddingAttr =
      ct::PaddingValueAttr::get(b.getContext(), ct::PaddingValue::zero);

  // Identity dimension map
  SmallVector<int32_t> dimMap(tileShape.size());
  std::iota(dimMap.begin(), dimMap.end(), 0);

  // Create partition view
  auto partitionViewT = ct::PartitionViewType::get(
      b.getContext(), b.getDenseI32ArrayAttr(tileShape), tensorViewT,
      /*dim_map=*/dimMap,
      /*padding_value=*/paddingAttr);
  auto partitionView =
      ct::MakePartitionViewOp::create(b, loc, partitionViewT, tensorView);

  return partitionView;
}

void CodegenTiles::genModule() {
  OpBuilder::InsertionGuard insertionGuard(b);
  auto loc = b.getUnknownLoc();
  module = ct::ModuleOp::create(b, loc, moduleName);

  auto ptrT = ct::TileType::get({}, ct::PointerType::get(b.getF16Type()));

  // Create entry
  b.setInsertionPointToStart(&module->getBody().front());
  SmallVector<Type> argTypes(einsum.ins.size() + 1, ptrT);
  auto fnT = b.getFunctionType(argTypes, {});
  auto entry = ct::EntryOp::create(b, loc, entryName, fnT,
                                   /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr,
                                   /*optimization_hints=*/nullptr);
  auto *args = entry.addEntryBlock();

  // Build einsum kernel
  b.setInsertionPointToStart(args);
  buildEinsum(loc, args);

  // Create empty return
  b.setInsertionPointToEnd(args);
  ct::ReturnOp::create(b, loc);
}

std::string CodegenTiles::emitBytecode() {
  genModule();

  std::string bytes;
  llvm::raw_string_ostream stream(bytes);

  // Write bytecode from module.
  if (mlir::failed(mlir::verify(*module)) ||
      mlir::failed(ct::writeBytecode(stream, *module)))
    throw std::runtime_error("failed to generate CUDA Tile bytecode");

  return bytes;
}

Value CodegenTiles::emitIndex(Location loc, int64_t value) {
  auto type = ct::TileType::get({}, b.getI64Type());
  return ct::ConstantOp::create(b, loc, DenseIntElementsAttr::get(type, value));
}

CodegenTiles::TileConfig CodegenTiles::selectTileConfig() {
  std::map<char, int> extents = einsum.getExtents();

  if (!einsum.out.empty()) {
    auto dim = einsum.out.back();
    auto width =
        static_cast<int32_t>(llvm::PowerOf2Ceil(std::min(32, extents.at(dim))));
    return {dim, width};
  }

  if (!einsum.indices.empty()) {
    auto dim = einsum.indices.back();
    auto width = std::gcd(32, extents.at(dim));
    return {dim, width};
  }

  throw std::runtime_error("undetermined tile config");
}

void CodegenTiles::buildEinsum(Location loc, Block *args) {
  if (llvm::is_contained(einsum.outSizes, 0))
    return;

  auto tile = selectTileConfig();

  auto tokenT = ct::TokenType::get(&context);
  auto tileT = ct::TileType::get({tile.width}, b.getF16Type());
  auto zeroAttr = b.getFloatAttr(b.getF16Type(), 0);

  /// Maps dimension name to its length.
  std::map<char, int> extents = einsum.getExtents();

  /// Maps dimension name to its iteration MLIR SSA value.
  std::map<char, Value> coordinates;

  Value zero = emitIndex(loc, 0);
  Value one = emitIndex(loc, 1);

  /// Creates a for loop that loops over the label and setting the insertion
  /// point to the body of the generated loop.
  ///
  /// TODO: Parallelize this to not use ForOp.
  auto loopOver = [&](char label, Value initial = {}) {
    int64_t extent = extents.at(label);

    // Ensures that the loop include the last partial tile.
    if (label == tile.dim)
      extent = llvm::divideCeil(extent, tile.width);

    auto loop = ct::ForOp::create(
        b, loc, /*lowerBound=*/zero, /*upperBound=*/emitIndex(loc, extent),
        /*step=*/one, initial ? ValueRange{initial} : ValueRange{});

    // Immediately go into the loop body.
    b.setInsertionPointToStart(loop.getBody());

    // Store the SSA value to map with the label.
    coordinates[label] = loop.getInductionVar();
    return loop;
  };

  auto viewAt = [&](Value ptr, StringRef labels, ArrayRef<int> shape,
                    bool colMajor) {
    Value offset;
    int64_t stride = 1;
    int64_t laneStride = 0;

    for (size_t i = 0; i < shape.size(); ++i) {
      size_t axis = colMajor ? i : shape.size() - 1 - i;

      char label = labels[axis];
      if (label == tile.dim) {
        if (llvm::AddOverflow(laneStride, stride, laneStride))
          throw std::overflow_error("einsum diagonal stride exceeds i64");
      } else if (shape[axis] > 1) {
        Value term = coordinates.at(label);
        if (stride != 1)
          term = ct::MulIOp::create(b, loc, term, emitIndex(loc, stride));
        offset = offset ? ct::AddIOp::create(b, loc, offset, term).getResult()
                        : term;
      }

      if (llvm::MulOverflow(stride, int64_t(shape[axis]), stride))
        throw std::overflow_error("einsum buffer exceeds i64 indexing");
    }

    if (offset)
      ptr = ct::OffsetOp::create(b, loc, ptr, offset);

    if (laneStride)
      return partition(loc, ptr, {extents.at(tile.dim)}, {laneStride},
                       {tile.width});
    return partition(loc, ptr, {1}, {1}, {1});
  };

  // ---------------------------------------------------------------------------
  // Actual building the loops and such
  // ---------------------------------------------------------------------------
  //
  // --- Example ---
  //
  // Einsum: ij,jk->ik
  // Tensors: A, B, C
  // Parallel indices: i, k
  // Reduction indices: j
  //
  // ```pseudocode
  // loop over i:
  //   loop over k:
  //     acc = 0
  //     loop over j:
  //       acc += A[ij] * B[jk]
  //     C[ik] = acc
  // ```

  // Loop over every parallel indices.
  //
  // TODO: The current implementation still uses for loops to loop over the
  // indices. The next step should be parallelizing them.
  for (char label : einsum.parallelIndices)
    loopOver(label);

  Value result;

  // Initialize accumulator to zero, if the einsum has a reduction.
  if (einsum.hasReduction())
    result = ct::ConstantOp::create(
        b, loc, DenseFPElementsAttr::get(tileT, zeroAttr.getValue()));

  if (!einsum.isEmptySum()) {
    // Create and save reduction loops.
    SmallVector<ct::ForOp> redLoops;
    for (char label : einsum.reductionIndices) {
      auto loop = loopOver(label, result);
      redLoops.push_back(loop);
      result = loop.getRegionIterValues().front();
    }

    Value product;
    for (auto [idx, label, size] : einsum.operands()) {
      auto view = viewAt(args->getArgument(idx), label, size,
                         idx == 1 && label.size() == 2);
      Value tileIndex = tile.dim && label.find(tile.dim) != std::string::npos
                            ? coordinates.at(tile.dim)
                            : zero;
      auto loadType = view.getType().getViewTileType();
      Value factor =
          ct::LoadViewTkoOp::create(
              b, loc, loadType, tokenT, ct::MemoryOrderingSemantics::WEAK,
              nullptr, view, ValueRange{tileIndex}, Value{}, nullptr)
              .getTile();

      if (loadType != tileT)
        factor = ct::BroadcastOp::create(b, loc, tileT, factor);
      if (product)
        factor = ct::MulFOp::create(b, loc, product, factor,
                                    ct::RoundingMode::NEAREST_EVEN);

      product = factor;
    }

    if (!redLoops.empty())
      product = ct::AddFOp::create(b, loc, result, product,
                                   ct::RoundingMode::NEAREST_EVEN);
    result = product;
    for (auto loop : llvm::reverse(redLoops)) {
      ct::ContinueOp::create(b, loc, ValueRange{result});
      b.setInsertionPointAfter(loop);
      result = loop.getResult(0);
    }
  }

  if (einsum.out.empty() && tile.width > 1) {
    auto reduce = ct::ReduceOp::create(b, loc, ValueRange{result}, 0u,
                                       b.getArrayAttr({zeroAttr}));
    auto scalar = ct::TileType::get({}, b.getF16Type());
    auto *body =
        b.createBlock(&reduce.getBody(), {}, {scalar, scalar}, {loc, loc});
    Value sum =
        ct::AddFOp::create(b, loc, body->getArgument(0), body->getArgument(1),
                           ct::RoundingMode::NEAREST_EVEN);
    ct::YieldOp::create(b, loc, ValueRange{sum});
    b.setInsertionPointAfter(reduce);
    result = ct::ReshapeOp::create(
        b, loc, ct::TileType::get({1}, b.getF16Type()), reduce.getResult(0));
  }

  auto output =
      viewAt(args->getArguments().back(), einsum.out, einsum.outSizes, false);
  Value tileIndex = einsum.out.empty() ? zero : coordinates.at(tile.dim);

  // Store result into output.
  ct::StoreViewTkoOp::create(b, loc, ct::MemoryOrderingSemantics::WEAK,
                             /*memory_scope=*/nullptr,
                             /*tile=*/result, /*view=*/output,
                             /*index=*/ValueRange{tileIndex}, /*token=*/Value{},
                             /*optimization_hints=*/nullptr);
}

std::size_t CodegenTiles::getOutputBytesize() {
  std::size_t size = sizeof(__half);
  for (auto sz : einsum.outSizes) {
    size *= sz;
  }
  return size;
}

void CodegenTiles::printTileIR() {
  if (!module)
    return;
  module->print(llvm::outs());
}

} // namespace spruce
