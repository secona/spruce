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
#include <stdexcept>
#include <utility>

namespace spruce {

using namespace mlir;

// -----------------------------------------------------------------------------
// CodegenTiles
// -----------------------------------------------------------------------------

CodegenTiles::CodegenTiles(const Einsum &einsum, const TileLayout &layout)
    : b(&context), einsum(einsum), layout(layout) {
  context.getOrLoadDialect<ct::CudaTileDialect>();
}

void CodegenTiles::genModule() {
  OpBuilder::InsertionGuard insertionGuard(b);
  auto loc = b.getUnknownLoc();
  module = ct::ModuleOp::create(b, loc, moduleName);

  auto ptrT = ct::TileType::get({}, ct::PointerType::get(b.getF16Type()));

  // Create entry
  b.setInsertionPointToStart(&module->getBody().front());
  SmallVector<Type> argTypes(einsum.ins.size() + 1, ptrT);
  if (layout.getOutputTileCount() == 0)
    argTypes.clear();
  else
    argTypes.push_back(
        ct::TileType::get({}, ct::PointerType::get(b.getI64Type())));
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

std::size_t CodegenTiles::getOutputBytesize() {
  return layout.spa.output.getPackedElements() * sizeof(__half);
}

void CodegenTiles::printTileIR() {
  if (!module)
    return;
  module->print(llvm::outs());
}

// -----------------------------------------------------------------------------
// Packed tiles
// -----------------------------------------------------------------------------

namespace {

class TileScheduleBuilder {
  struct ReductionAxis {
    char label;
    int extent;
    int width;
    int coordinate = 0;
  };

  const Einsum &einsum;
  const SparsityPropagation &spa;
  std::map<char, int> tileCoordinates;
  llvm::SmallVector<ReductionAxis> reduction;

  void appendContribution() {
    llvm::SmallVector<int64_t> slots;
    for (auto [labels, input] : llvm::zip_equal(einsum.ins, spa.inputs)) {
      TileCoordinate tile;
      for (char label : labels)
        tile.push_back(tileCoordinates.at(label));
      const auto &tiles = input.getTiles();
      auto match = llvm::lower_bound(tiles, tile);
      if (match == tiles.end() || *match != tile)
        return;
      slots.push_back(match - tiles.begin());
    }

    // Each entry stores the operand slots, the outer reduction coordinates
    // within their tiles, and the number of elements in the innermost span.
    work.insert(work.end(), slots.begin(), slots.end());
    if (!reduction.empty()) {
      for (const auto &axis : llvm::drop_end(reduction))
        work.push_back(axis.coordinate % axis.width);
      const auto &last = reduction.back();
      work.push_back(std::min(last.width, last.extent - last.coordinate));
    }
  }

  void visitReduction(size_t depth) {
    if (depth == reduction.size()) {
      appendContribution();
      return;
    }

    // Visit elements in reduction order, grouping only the innermost axis.
    auto &axis = reduction[depth];
    int step = depth + 1 == reduction.size() ? axis.width : 1;
    for (axis.coordinate = 0; axis.coordinate < axis.extent;
         axis.coordinate += step) {
      tileCoordinates[axis.label] = axis.coordinate / axis.width;
      visitReduction(depth + 1);
    }
  }

public:
  std::vector<TileCoordinate> outputTiles;
  std::vector<int64_t> offsets{0};
  std::vector<int64_t> work;

  TileScheduleBuilder(const Einsum &einsum, const SparsityPropagation &spa)
      : einsum(einsum), spa(spa) {
    std::map<char, int> sizes;
    for (auto [labels, input] : llvm::zip_equal(einsum.ins, spa.inputs))
      for (auto [label, width] : llvm::zip_equal(labels, input.getTileShape()))
        sizes.emplace(label, width);

    for (char label : einsum.reductionIndices)
      reduction.push_back({label, einsum.extents.at(label), sizes.at(label)});
  }

  void build() {
    for (const auto &tile : spa.output.getTiles()) {
      for (auto [label, coordinate] : llvm::zip_equal(einsum.out, tile))
        tileCoordinates[label] = coordinate;
      size_t start = work.size();
      visitReduction(0);
      if (start != work.size()) {
        outputTiles.push_back(tile);
        offsets.push_back(work.size());
      }
    }
  }
};

} // namespace

TileLayout::TileLayout(const Einsum &einsum, SparsityPropagation spa)
    : spa(std::move(spa)) {
  TileScheduleBuilder builder(einsum, this->spa);
  builder.build();
  this->spa.output.tiles = std::move(builder.outputTiles);

  // Remap the scheduled slots to compact buffers containing just the used
  // tiles.
  size_t stride = einsum.ins.size() + einsum.reductionIndices.size();
  for (auto [operand, selection] : llvm::enumerate(this->spa.inputs)) {
    auto &tiles = selection.tiles;
    std::vector<int64_t> remap(tiles.size(), -1);
    for (size_t i = operand; i < builder.work.size(); i += stride)
      remap[builder.work[i]] = 0;

    size_t count = 0;
    for (size_t i = 0; i < tiles.size(); ++i) {
      if (remap[i] < 0)
        continue;
      remap[i] = count;
      if (count != i)
        tiles[count] = std::move(tiles[i]);
      ++count;
    }
    tiles.resize(count);

    for (size_t i = operand; i < builder.work.size(); i += stride)
      builder.work[i] = remap[builder.work[i]];
  }

  if (!getOutputTileCount())
    return;

  // The first entries delimit the work for each output slot.
  schedule = std::move(builder.offsets);
  const auto &output = this->spa.output;
  for (auto [axis, width] : llvm::enumerate(output.getTileShape())) {
    int extent = output.getShape()[axis];
    if (extent % width == 0) {
      edgeOffsets.push_back(-1);
      continue;
    }
    edgeOffsets.push_back(schedule.size());
    for (const auto &tile : output.getTiles())
      schedule.push_back(std::min(width, extent - tile[axis] * width));
  }
  for (auto &offset :
       llvm::MutableArrayRef(schedule).take_front(getOutputTileCount() + 1))
    offset += schedule.size();

  schedule.insert(schedule.end(), builder.work.begin(), builder.work.end());
}

unsigned TileLayout::getGridSize() const {
  // Each block handles additional slots by striding over larger output grids.
  return std::min<size_t>(getOutputTileCount(), 65535);
}

namespace {

/// Emits an einsum whose operands and output are stored as packed tiles.
class PackedEinsum {
  OpBuilder &b;
  Location loc;
  const Einsum &einsum;
  const TileLayout &layout;
  Block::BlockArgListType args;

  ct::TileType scalarIndexType;
  ct::TileType laneIndexType;
  ct::TileType valueType;
  ct::TokenType tokenType;
  Value zero;
  Value one;
  Value zeroValue;
  Value lanes;
  Value edgeMask;
  std::map<char, Value> localCoordinates;

  // This shape lowers to Tensor Core instructions on the Ampere target.
  static constexpr int64_t mmaWidth = 32;
  static constexpr int64_t mmaShape[] = {mmaWidth, mmaWidth};

  Value index(int64_t value) {
    return ct::ConstantOp::create(
        b, loc, scalarIndexType,
        DenseIntElementsAttr::get(scalarIndexType, value));
  }

  Value indexLike(Value like, int64_t value) {
    auto type = cast<ct::TileType>(like.getType());
    return ct::ConstantOp::create(b, loc, type,
                                  DenseIntElementsAttr::get(type, value));
  }

  Value times(Value value, int64_t factor) {
    if (factor == 1)
      return value;
    return ct::MulIOp::create(b, loc, value, indexLike(value, factor));
  }

  Value divide(Value value, int64_t divisor) {
    if (divisor == 1)
      return value;
    return ct::DivIOp::create(b, loc, value, indexLike(value, divisor),
                              ct::Signedness::Unsigned);
  }

  Value remainder(Value value, int64_t divisor) {
    if (divisor == 1)
      return indexLike(value, 0);
    return ct::RemIOp::create(b, loc, value, indexLike(value, divisor),
                              ct::Signedness::Unsigned);
  }

  Value broadcast(Value scalar) {
    auto type = cast<ct::TileType>(scalar.getType());

    if (type.getRank() != 0)
      return scalar;

    auto single = ct::TileType::get(b.getContext(), {1}, type.getElementType());

    auto value = ct::ReshapeOp::create(b, loc, single, scalar);

    auto resultType = ct::TileType::get(
        b.getContext(), laneIndexType.getShape(), type.getElementType());

    if (single == resultType)
      return value;

    return ct::BroadcastOp::create(b, loc, resultType, value);
  }

  Value compare(ct::ComparisonPredicate predicate, Value lhs, Value rhs) {
    return ct::CmpIOp::create(b, loc, predicate, lhs, rhs,
                              ct::Signedness::Signed);
  }

  Value load(ct::TileType type, Value pointer, Value mask = {},
             Value padding = {}) {
    return ct::LoadPtrTkoOp::create(b, loc, type, tokenType,
                                    ct::MemoryOrderingSemantics::WEAK, nullptr,
                                    pointer, mask, padding, Value{}, nullptr)
        .getResult();
  }

  Value scheduleAt(Value offset, int64_t field = 0) {
    if (field != 0)
      offset = ct::AddIOp::create(b, loc, offset, index(field));
    auto ptr = ct::OffsetOp::create(b, loc, args.back(), offset);
    return load(scalarIndexType, ptr);
  }

  SmallVector<Value> loadSlots(Value work) {
    SmallVector<Value> slots;
    for (size_t i = 0; i < einsum.ins.size(); ++i)
      slots.push_back(scheduleAt(work, i));
    return slots;
  }

  Value loadInput(size_t operand, Value slot) {
    const auto &selection = layout.spa.inputs[operand];
    Value local = broadcast(zero);
    for (auto [label, size] :
         llvm::zip_equal(einsum.ins[operand], selection.getTileShape()))
      local = ct::AddIOp::create(b, loc, times(local, size),
                                 broadcast(localCoordinates.at(label)));

    auto base = ct::OffsetOp::create(b, loc, args[operand],
                                     times(slot, selection.getTileElements()));
    auto ptr = ct::OffsetOp::create(b, loc, broadcast(base), local);
    return load(valueType, ptr, edgeMask, edgeMask ? zeroValue : Value{});
  }

  Value product(ValueRange slots) {
    Value result = loadInput(0, slots[0]);
    for (size_t i = 1; i < slots.size(); ++i)
      result = ct::MulFOp::create(b, loc, result, loadInput(i, slots[i]),
                                  ct::RoundingMode::NEAREST_EVEN);
    return result;
  }

  Value accumulate(Value work, Value initial) {
    auto slots = loadSlots(work);
    size_t field = einsum.ins.size();
    for (char label : llvm::drop_end(einsum.reductionIndices))
      localCoordinates[label] = scheduleAt(work, field++);

    auto count = scheduleAt(work, field);
    char innerLabel = einsum.reductionIndices.back();
    auto loop = ct::ForOp::create(
        b, loc, zero, count, one, ValueRange{initial},
        [&](OpBuilder &, Location, Value local, ValueRange acc) {
          localCoordinates[innerLabel] = local;
          auto sum = ct::AddFOp::create(b, loc, acc[0], product(slots),
                                        ct::RoundingMode::NEAREST_EVEN);
          ct::ContinueOp::create(b, loc, ValueRange{sum});
        });
    return loop.getResult(0);
  }

  ct::TileType mmaInputType() {
    if (!llvm::equal(layout.spa.output.getTileShape(), mmaShape))
      return {};

    const char i = einsum.out[0], r = einsum.out[1];
    const auto &ins = einsum.ins;
    const auto &reduction = einsum.reductionIndices;
    const auto &inputs = layout.spa.inputs;
    if (ins.size() == 2 && reduction.size() == 1) {
      const char k = reduction[0];
      if (ins[0] != std::string{i, k} || ins[1] != std::string{k, r} ||
          !llvm::equal(inputs[0].getTileShape(), mmaShape) ||
          !llvm::equal(inputs[1].getTileShape(), mmaShape))
        return {};
    } else if (ins.size() == 3 && reduction.size() == 2) {
      const char j = reduction[0], k = reduction[1];
      constexpr int64_t xShape[] = {mmaWidth, 1, mmaWidth};
      constexpr int64_t bShape[] = {1, mmaWidth};
      if (ins[0] != std::string{i, j, k} || ins[1] != std::string{j, r} ||
          ins[2] != std::string{k, r} ||
          !llvm::equal(inputs[0].getTileShape(), xShape) ||
          !llvm::equal(inputs[1].getTileShape(), bShape) ||
          !llvm::equal(inputs[2].getTileShape(), mmaShape))
        return {};
    } else {
      return {};
    }

    return ct::TileType::get(b.getContext(), mmaShape, b.getF16Type());
  }

  Value loadPacked(size_t operand, Value slot, Value offsets) {
    auto base = ct::OffsetOp::create(
        b, loc, args[operand],
        times(slot, layout.spa.inputs[operand].getTileElements()));
    auto ptr = ct::OffsetOp::create(b, loc, broadcast(base), offsets);
    return load(valueType, ptr);
  }

  Value loadMatrix(size_t operand, Value slot, ct::TileType matrixType) {
    return ct::ReshapeOp::create(b, loc, matrixType,
                                 loadPacked(operand, slot, lanes));
  }

  Value accumulateMma(Value work, Value accumulator, Value zeroAccumulator,
                      ct::TileType matrixType) {
    const bool mttkrp = einsum.ins.size() == 3;
    const size_t rhsOperand = mttkrp ? 2 : 1;
    auto lhs = loadMatrix(0, scheduleAt(work), matrixType);
    auto rhs = loadMatrix(rhsOperand, scheduleAt(work, rhsOperand), matrixType);
    auto partial = ct::MmaFOp::create(b, loc, lhs, rhs,
                                    mttkrp ? zeroAccumulator : accumulator);
    if (!mttkrp)
      return partial;

    auto columns = localCoordinates.at(einsum.out[1]);
    auto row = loadPacked(1, scheduleAt(work, 1), columns);
    auto scales = ct::ReshapeOp::create(b, loc, matrixType, row);
    auto scalesF32 = ct::FToFOp::create(b, loc, accumulator.getType(), scales);
    auto scaled = ct::MulFOp::create(b, loc, partial, scalesF32,
                                    ct::RoundingMode::NEAREST_EVEN);
    return ct::AddFOp::create(b, loc, accumulator, scaled,
                              ct::RoundingMode::NEAREST_EVEN);
  }

  Value reduce(Value slot, Value begin, ct::TileType matrixType) {
    Value initial = zeroValue;
    if (matrixType) {
      auto accType = ct::TileType::get(b.getContext(), matrixType.getShape(),
                                      b.getF32Type());
      initial = ct::ConstantOp::create(
          b, loc, accType,
          DenseFPElementsAttr::get(accType, b.getF32FloatAttr(0).getValue()));
    }

    auto end = scheduleAt(slot, 1);
    auto stride = index(einsum.ins.size() + einsum.reductionIndices.size());
    auto loop = ct::ForOp::create(
        b, loc, begin, end, stride, ValueRange{initial},
        [&](OpBuilder &, Location, Value work, ValueRange acc) {
          Value sum = matrixType ? accumulateMma(work, acc[0], initial, matrixType)
                                 : accumulate(work, acc[0]);
          ct::ContinueOp::create(b, loc, ValueRange{sum});
        });
    Value result = loop.getResult(0);
    if (matrixType) {
      result = ct::FToFOp::create(b, loc, matrixType, result);
      result = ct::ReshapeOp::create(b, loc, valueType, result);
    }
    return result;
  }

  void setOutputCoordinates(Value slot) {
    const auto &output = layout.spa.output;
    int64_t stride = 1;
    for (size_t axis = einsum.out.size(); axis-- > 0;) {
      int64_t width = output.getTileShape()[axis];
      Value local = remainder(divide(lanes, stride), width);
      localCoordinates[einsum.out[axis]] = local;
      stride *= width;

      int64_t edgeOffset = layout.edgeOffsets[axis];
      if (edgeOffset >= 0) {
        auto extent = broadcast(scheduleAt(slot, edgeOffset));
        auto valid = compare(ct::ComparisonPredicate::LESS_THAN, local, extent);
        edgeMask = edgeMask
                       ? ct::AndIOp::create(b, loc, edgeMask, valid).getResult()
                       : valid;
      }
    }
  }

  void emitOutput(Value slot) {
    setOutputCoordinates(slot);
    auto begin = scheduleAt(slot);
    Value result = einsum.hasReduction() ? reduce(slot, begin, mmaInputType())
                                         : product(loadSlots(begin));
    if (edgeMask)
      result = ct::SelectOp::create(b, loc, edgeMask, result, zeroValue);

    auto base =
        ct::OffsetOp::create(b, loc, args[einsum.ins.size()],
                             times(slot, layout.spa.output.getTileElements()));
    auto ptr = ct::OffsetOp::create(b, loc, broadcast(base), lanes);
    ct::StorePtrTkoOp::create(b, loc, tokenType,
                              ct::MemoryOrderingSemantics::WEAK, nullptr, ptr,
                              result, Value{}, Value{}, nullptr);
  }

public:
  PackedEinsum(OpBuilder &b, Location loc, const Einsum &einsum,
               const TileLayout &layout, Block::BlockArgListType args)
      : b(b), loc(loc), einsum(einsum), layout(layout), args(args),
        scalarIndexType(ct::TileType::get(b.getContext(), {}, b.getI64Type())),
        laneIndexType(ct::TileType::get(
            b.getContext(), {int64_t(layout.spa.output.getTileElements())},
            b.getI64Type())),
        valueType(ct::TileType::get(b.getContext(), laneIndexType.getShape(),
                                    b.getF16Type())),
        tokenType(ct::TokenType::get(b.getContext())) {}

  void emit() {
    zero = index(0);
    one = index(1);
    zeroValue = ct::ConstantOp::create(
        b, loc, valueType,
        DenseFPElementsAttr::get(valueType,
                                 b.getFloatAttr(b.getF16Type(), 0).getValue()));
    lanes = ct::IotaOp::create(b, loc, laneIndexType);

    auto block = ct::GetTileBlockIdOp::create(b, loc).getBlockIdX();
    auto slot = ct::ExtIOp::create(b, loc, scalarIndexType, block,
                                   ct::Signedness::Unsigned);
    if (layout.getOutputTileCount() == layout.getGridSize()) {
      emitOutput(slot);
      return;
    }
    ct::ForOp::create(b, loc, slot, index(layout.getOutputTileCount()),
                      index(layout.getGridSize()), ValueRange{},
                      [&](OpBuilder &, Location, Value next, ValueRange) {
                        emitOutput(next);
                        ct::ContinueOp::create(b, loc);
                      });
  }
};

} // namespace

void CodegenTiles::buildEinsum(Location loc, Block *args) {
  if (layout.getOutputTileCount() != 0)
    PackedEinsum(b, loc, einsum, layout, args->getArguments()).emit();
}

} // namespace spruce
