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
  module = std::make_unique<llvm::Module>("spruce_host", *ctx);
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

void CodegenDevice::genKernelFn() {
  auto *globalPtrT = b->getPtrTy(llvm::NVPTXAS::ADDRESS_SPACE_GLOBAL);

  auto *halfT = b->getHalfTy();
  auto *half2T = llvm::FixedVectorType::get(halfT, 2);
  const llvm::Align halfAlign(2);

  auto *fnT = llvm::FunctionType::get(
      b->getVoidTy(), {globalPtrT, globalPtrT, globalPtrT}, false);
  auto *fn = llvm::Function::Create(fnT, llvm::Function::ExternalLinkage, "add",
                                    *module);

  fn->setCallingConv(llvm::CallingConv::PTX_Kernel);

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", fn);
  b->SetInsertPoint(entry);

  auto *lhs = fn->getArg(0);
  auto *rhs = fn->getArg(1);
  auto *result = fn->getArg(2);

  auto pairAt = [&](llvm::Value *base, llvm::Value *index) {
    return b->CreateInBoundsGEP(half2T, base, index);
  };

  auto *laneId =
      b->CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_laneid, {});
  auto *lane32 = b->CreateAdd(laneId, b->getInt32(32));

  auto *a0a1 = b->CreateAlignedLoad(half2T, pairAt(lhs, laneId), halfAlign);
  auto *a2a3 = b->CreateAlignedLoad(half2T, pairAt(lhs, lane32), halfAlign);
  auto *b0b1 = b->CreateAlignedLoad(half2T, pairAt(rhs, laneId), halfAlign);

  auto *zero = llvm::Constant::getNullValue(half2T);

  auto *product =
      b->CreateIntrinsic(llvm::Intrinsic::nvvm_mma_m16n8k8_row_col_f16_f16,
                         {a0a1, a2a3, b0b1, zero, zero});

  auto *c0c1 = b->CreateExtractValue(product, {0});
  auto *c2c3 = b->CreateExtractValue(product, {1});

  b->CreateAlignedStore(c0c1, pairAt(result, laneId), halfAlign);
  b->CreateAlignedStore(c2c3, pairAt(result, lane32), halfAlign);

  b->CreateRetVoid();
}

std::string CodegenDevice::emitPTX() {
  genKernelFn();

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
