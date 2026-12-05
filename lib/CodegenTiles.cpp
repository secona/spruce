#include "spruce/CodegenTiles.h"

#include "cuda_tile/Bytecode/Writer/BytecodeWriter.h"
#include "cuda_tile/Dialect/CudaTile/IR/Dialect.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace spruce {

using namespace mlir;

constexpr int tileM = 16, tileN = 8, tileK = 8;

ct::MakePartitionViewOp CodegenTiles::partition(Location loc, Value ptr,
                                              ArrayRef<int64_t> shape,
                                              ArrayRef<int64_t> strides,
                                              ArrayRef<int32_t> tileShape) {
  auto tensor =
      ct::TensorViewType::get(b.getContext(), b.getF16Type(), shape, strides);
  auto view = ct::MakeTensorViewOp::create(b, loc, tensor, ptr, ValueRange{},
                                           ValueRange{});
  auto padding =
      ct::PaddingValueAttr::get(b.getContext(), ct::PaddingValue::zero);
  auto type = ct::PartitionViewType::get(b.getContext(),
                                         b.getDenseI32ArrayAttr(tileShape),
                                         tensor, {0, 1}, padding);
  return ct::MakePartitionViewOp::create(b, loc, type, view);
}

CodegenTiles::CodegenTiles(const Einsum &einsum, CodegenDeviceOptions opt)
    : einsum(einsum), b(&context) {
  context.getOrLoadDialect<ct::CudaTileDialect>();
}

std::string CodegenTiles::emitBytecode() {
  auto loc = b.getUnknownLoc();
  mlir::OwningOpRef<ct::ModuleOp> module(
      ct::ModuleOp::create(b, loc, moduleName));

  b.setInsertionPointToStart(&module->getBody().front());

  auto ptrT = ct::TileType::get({}, ct::PointerType::get(b.getF16Type()));
  auto fnT = b.getFunctionType({ptrT, ptrT, ptrT}, {});
  auto entry = ct::EntryOp::create(b, loc, entryName, fnT,
                                   /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr,
                                   /*optimization_hints=*/nullptr);

  auto *args = entry.addEntryBlock();
  b.setInsertionPointToStart(args);

  buildMatmul(loc, args);
  ct::ReturnOp::create(b, loc);

  module->print(llvm::outs());

  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  if (mlir::failed(mlir::verify(*module)) ||
      mlir::failed(ct::writeBytecode(stream, *module)))
    throw std::runtime_error("failed to generate CUDA Tile bytecode");

  return bytes;
}

void CodegenTiles::buildMatmul(Location loc, Block *args) {
  auto szM = einsum.insSizes[0][0];
  auto szN = einsum.insSizes[1][1];
  auto szK = einsum.insSizes[0][1];

  auto index = [&](int64_t value) {
    auto type = ct::TileType::get({}, b.getI64Type());
    auto attr = DenseIntElementsAttr::get(type, value);
    return ct::ConstantOp::create(b, loc, attr);
  };

  int64_t cols = llvm::divideCeil(szN, tileN);
  int64_t rows = llvm::divideCeil(szM, tileM);

  auto zero = index(0);
  auto one = index(1);
  auto tileCols = index(cols);
  auto count = index(cols * rows);

  auto c = partition(loc, args->getArgument(2), {szM, szN}, {szN, 1}, {tileM, tileN});
  auto accType = ct::TileType::get({tileM, tileN}, b.getF16Type());

  auto attr = DenseFPElementsAttr::get(
      accType, b.getFloatAttr(b.getF16Type(), 0).getValue());
  Value initial = ct::ConstantOp::create(b, loc, attr);

  auto tiles = ct::ForOp::create(b, loc, zero, count, one);
  b.setInsertionPointToStart(tiles.getBody());
  Value id = tiles.getInductionVar();
  Value row =
      ct::DivIOp::create(b, loc, id, tileCols, ct::Signedness::Unsigned);
  Value col =
      ct::RemIOp::create(b, loc, id, tileCols, ct::Signedness::Unsigned);
  Value result = initial;
  constexpr auto weak = ct::MemoryOrderingSemantics::WEAK;
  if (szK) {
    auto a =
        partition(loc, args->getArgument(0), {szM, szK}, {szK, 1}, {tileM, tileK});
    auto rhs =
        partition(loc, args->getArgument(1), {szK, szN}, {1, szK}, {tileK, tileN});
    auto reduce =
        ct::ForOp::create(b, loc, zero, index(llvm::divideCeil(szK, tileK)), one,
                          ValueRange{initial});
    b.setInsertionPointToStart(reduce.getBody());
    Value p = reduce.getInductionVar();
    auto load = [&](ct::MakePartitionViewOp view, Value i, Value j) {
      auto type = cast<ct::PartitionViewType>(view.getType()).getViewTileType();
      return ct::LoadViewTkoOp::create(
                 b, loc, type, ct::TokenType::get(b.getContext()), weak,
                 nullptr, view, ValueRange{i, j}, Value{}, nullptr)
          .getTile();
    };
    Value product =
        ct::MmaFOp::create(b, loc, load(a, row, p), load(rhs, p, col),
                           reduce.getRegionIterValues()[0]);
    ct::ContinueOp::create(b, loc, ValueRange{product});
    b.setInsertionPointAfter(reduce);
    result = reduce.getResult(0);
  }
  ct::StoreViewTkoOp::create(b, loc, weak, nullptr, result, c,
                             ValueRange{row, col}, Value{}, nullptr);
  b.setInsertionPointAfter(tiles);
}

std::size_t CodegenTiles::getOutputBytesize() {
  std::size_t size = sizeof(__half);
  for (auto sz : einsum.outSizes)
    size *= sz;
  return size;
}

} // namespace spruce
