#include "spruce/Codegen.h"

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/NVPTXAddrSpace.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"

#include <memory>

namespace spruce {

void initializeCodegen() {
  static const bool initialized = [] {
    llvm::InitializeAllTargetInfos();
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
    return true;
  }();

  (void)initialized;
}

// -----------------------------------------------------------------------------
// CodegenHost
// -----------------------------------------------------------------------------

CodegenHost::CodegenHost(llvm::orc::LLJIT &jit)
    : jit(jit) {
  ctx = std::make_unique<llvm::LLVMContext>();
  module = std::make_unique<llvm::Module>("spruce", *ctx);
  b = std::make_unique<llvm::IRBuilder<>>(*ctx);

  module->setDataLayout(this->jit.getDataLayout());
  module->setTargetTriple(this->jit.getTargetTriple());
}

void CodegenHost::genLaunchFn() {
  auto *ptrT = b->getPtrTy();
  auto *i32T = b->getInt32Ty();
  auto *i64T = b->getInt64Ty();

  auto *fnT = llvm::FunctionType::get(i32T, {ptrT, ptrT, i32T, i32T, i64T},
                                      /*isVarArg=*/false);
  auto *fn = llvm::Function::Create(fnT, llvm::Function::ExternalLinkage,
                                    "launch_add", *module);

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", fn);
  b->SetInsertPoint(entry);

  auto *launch = fn->getArg(0);
  auto *kernel = fn->getArg(1);
  auto *a = fn->getArg(2);
  auto *rhs = fn->getArg(3);
  auto *result = fn->getArg(4);

  auto *aSlot = b->CreateAlloca(i32T);
  auto *bSlot = b->CreateAlloca(i32T);
  auto *resultSlot = b->CreateAlloca(i64T);

  b->CreateStore(a, aSlot);
  b->CreateStore(rhs, bSlot);
  b->CreateStore(result, resultSlot);

  auto *argsT = llvm::ArrayType::get(ptrT, 3);
  auto *args = b->CreateAlloca(argsT);

  llvm::Value *slots[] = {aSlot, bSlot, resultSlot};

  for (unsigned i = 0; i < 3; ++i) {
    auto *slot = b->CreateInBoundsGEP(
        argsT, args, {b->getInt32(0), b->getInt32(i)});
    b->CreateStore(slots[i], slot);
  }

  auto *launchType =
      llvm::FunctionType::get(i32T,
                              {
                                  ptrT,             // CUfunction
                                  i32T, i32T, i32T, // Grid dimensions
                                  i32T, i32T, i32T, // Block dimensions
                                  i32T,             // Shared memory bytes
                                  ptrT,             // CUstream
                                  ptrT,             // kernelParams
                                  ptrT              // extra
                              },
                              false);

  auto *null = llvm::ConstantPointerNull::get(ptrT);

  auto *status = b->CreateCall(
      launchType, launch,
      {kernel, b->getInt32(1), b->getInt32(1), b->getInt32(1),
       b->getInt32(1), b->getInt32(1), b->getInt32(1),
       b->getInt32(0), null, args, null});

  b->CreateRet(status);
}

CodegenHost::LaunchFn CodegenHost::emitLaunchFn() {
  genLaunchFn();

  llvm::ExitOnError exitOnError;

  module->print(llvm::outs(), nullptr);

  exitOnError(jit.addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx))));

  auto address = exitOnError(jit.lookup("launch_add"));
  auto addFn = address.toPtr<LaunchFn>();

  return addFn;
}

// -----------------------------------------------------------------------------
// CodegenDevice
// -----------------------------------------------------------------------------

CodegenDevice::CodegenDevice(CodegenDeviceOptions opt) {
  ctx = std::make_unique<llvm::LLVMContext>();
  module = std::make_unique<llvm::Module>("spruce_device", *ctx);
  b = std::make_unique<llvm::IRBuilder<>>(*ctx);

  llvm::Triple triple(opt.triple);

  std::string e;
  target = llvm::TargetRegistry::lookupTarget(triple, e);
  if (!target)
    throw std::runtime_error(e);

  machine.reset(target->createTargetMachine(
      triple, opt.cc, opt.ptx, llvm::TargetOptions{}, std::nullopt));
  if (!machine)
    throw std::runtime_error("cannot create target machine");

  module->setTargetTriple(triple);
  module->setDataLayout(machine->createDataLayout());
}

constexpr int tileM = 16, tileN = 8, tileK = 8;

void CodegenDevice::genKernelFn(int m, int n, int k) {
  auto *globalPtrT = b->getPtrTy(llvm::NVPTXAS::ADDRESS_SPACE_GLOBAL);

  auto *i64T = b->getInt64Ty();

  auto *halfT = b->getHalfTy();
  auto *half2T = llvm::FixedVectorType::get(halfT, 2);
  const llvm::Align halfAlign(2);

  const uint64_t tileCols = llvm::divideCeil(n, tileN);
  const uint64_t numTiles = llvm::divideCeil(m, tileM) * tileCols;

  auto *fnT = llvm::FunctionType::get(
      b->getVoidTy(), {globalPtrT, globalPtrT, globalPtrT}, false);
  auto *fn = llvm::Function::Create(fnT, llvm::Function::ExternalLinkage, "add",
                                    *module);

  fn->setCallingConv(llvm::CallingConv::PTX_Kernel);

  auto pairAt = [&](llvm::Value *base, llvm::Value *major, int stride,
                    llvm::Value *minor) {
    auto *majorxstride = b->CreateMul(major, b->getInt64(stride));
    auto *majorxstridepminor = b->CreateAdd(majorxstride, minor);
    return b->CreateGEP(halfT, base, majorxstridepminor);
  };

  auto inBounds = [&](llvm::Value *index, int extent,
                      int tileSize) -> llvm::Value * {
    if (extent % tileSize == 0)
      return b->getTrue();
    return b->CreateICmpULT(index, b->getInt64(extent));
  };

  auto pairMask = [&](llvm::Value *first, int extent, int tileSize) {
    auto *mask = b->CreateVectorSplat(2, inBounds(first, extent, tileSize));
    if (extent % 2) {
      auto *second = b->CreateAdd(first, b->getInt64(1));
      mask =
          b->CreateInsertElement(mask, inBounds(second, extent, tileSize), 1);
    }
    return mask;
  };

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", fn);
  auto *tile = llvm::BasicBlock::Create(*ctx, "tile", fn);
  auto *reduce = llvm::BasicBlock::Create(*ctx, "reduce", fn);
  auto *mma = llvm::BasicBlock::Create(*ctx, "mma", fn);
  auto *store = llvm::BasicBlock::Create(*ctx, "store", fn);
  auto *exit = llvm::BasicBlock::Create(*ctx, "exit", fn);

  // -- Entry

  b->SetInsertPoint(entry);

  auto *lhs = fn->getArg(0);
  auto *rhs = fn->getArg(1);
  auto *result = fn->getArg(2);

  // laneId = <gpu lane id>;
  auto *laneId =
      b->CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_laneid, {});

  // group = laneId / 4
  auto *laneIdDiv4 = b->CreateLShr(laneId, 2);
  auto *group = b->CreateZExt(laneIdDiv4, i64T);

  // pair = (laneId % 4) * 2;
  auto *laneIdAnd3 = b->CreateAnd(laneId, 3);
  auto *laneIdAnd3Mul2 = b->CreateMul(laneIdAnd3, b->getInt32(2));
  auto *pair = b->CreateZExt(laneIdAnd3Mul2, i64T);

  b->CreateBr(tile);

  // -- Tile

  b->SetInsertPoint(tile);

  auto *tileId = b->CreatePHI(i64T, 2, "tile.id");
  tileId->addIncoming(b->getInt64(0), entry);

  auto *rowBase = b->CreateMul(b->CreateUDiv(tileId, b->getInt64(tileCols)),
                               b->getInt64(tileM));
  auto *colBase = b->CreateMul(b->CreateURem(tileId, b->getInt64(tileCols)),
                               b->getInt64(tileN));

  auto *row0 = b->CreateAdd(rowBase, group);
  auto *row8 = b->CreateAdd(row0, b->getInt64(8));
  auto *bCol = b->CreateAdd(colBase, group);

  auto *row0Mask = b->CreateVectorSplat(2, inBounds(row0, m, tileM));
  auto *row8Mask = b->CreateVectorSplat(2, inBounds(row8, m, tileM));
  auto *bColMask = b->CreateVectorSplat(2, inBounds(bCol, n, tileN));

  b->CreateBr(reduce);

  // -- Reduce

  b->SetInsertPoint(reduce);

  auto *kBase = b->CreatePHI(i64T, 2, "k.base");
  auto *acc0 = b->CreatePHI(half2T, 2, "acc.top");
  auto *acc8 = b->CreatePHI(half2T, 2, "acc.bottom");

  auto *zero = llvm::Constant::getNullValue(half2T);

  kBase->addIncoming(b->getInt64(0), tile);
  acc0->addIncoming(zero, tile);
  acc8->addIncoming(zero, tile);

  b->CreateCondBr(b->CreateICmpULT(kBase, b->getInt64(k)), mma, store);

  // -- MMA

  b->SetInsertPoint(mma);

  auto *kPair = b->CreateAdd(kBase, pair);
  auto *kMask = pairMask(kPair, k, tileK);
  auto loadPair = [&](llvm::Value *base, llvm::Value *major,
                      llvm::Value *majorMask) {
    return b->CreateMaskedLoad(half2T, pairAt(base, major, k, kPair), halfAlign,
                               b->CreateAnd(majorMask, kMask), zero);
  };
  auto *a0a1 = loadPair(lhs, row0, row0Mask);
  auto *a2a3 = loadPair(lhs, row8, row8Mask);
  auto *b0b1 = loadPair(rhs, bCol, bColMask);

  auto *product =
      b->CreateIntrinsic(llvm::Intrinsic::nvvm_mma_m16n8k8_row_col_f16_f16,
                         {a0a1, a2a3, b0b1, acc0, acc8});

  acc0->addIncoming(b->CreateExtractValue(product, {0}), mma);
  acc8->addIncoming(b->CreateExtractValue(product, {1}), mma);
  kBase->addIncoming(b->CreateAdd(kBase, b->getInt64(tileK)), mma);

  b->CreateBr(reduce);

  // -- Store

  b->SetInsertPoint(store);

  auto *cCol = b->CreateAdd(colBase, pair);
  auto *cMask = pairMask(cCol, n, tileN);
  b->CreateMaskedStore(acc0, pairAt(result, row0, n, cCol), halfAlign,
                       b->CreateAnd(row0Mask, cMask));
  b->CreateMaskedStore(acc8, pairAt(result, row8, n, cCol), halfAlign,
                       b->CreateAnd(row8Mask, cMask));

  auto *nextTile = b->CreateAdd(tileId, b->getInt64(1));
  tileId->addIncoming(nextTile, store);

  auto cont = b->CreateICmpULT(nextTile, b->getInt64(numTiles));
  b->CreateCondBr(cont, tile, exit);

  // -- Exit

  b->SetInsertPoint(exit);
  b->CreateRetVoid();
}

std::string CodegenDevice::emitPTX(int m, int n, int k) {
  genKernelFn(m, n, k);

  if (llvm::verifyModule(*module, &llvm::errs()))
    throw std::runtime_error("invalid device LLVM IR");

  module->print(llvm::outs(), nullptr);

  llvm::SmallString<0> ptx;
  llvm::raw_svector_ostream output(ptx);

  llvm::legacy::PassManager passes;
  if (machine->addPassesToEmitFile(passes, output, nullptr,
                                   llvm::CodeGenFileType::AssemblyFile))
    throw std::runtime_error("cannot emit ptx");

  passes.run(*module);

  return ptx.str().str();
}

} // namespace spruce
