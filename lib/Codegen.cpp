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

CodegenHost::LaunchFn CodegenHost::genLaunchFn() {
  llvm::ExitOnError exitOnError;

  auto ctx = std::make_unique<llvm::LLVMContext>();
  auto module = std::make_unique<llvm::Module>("spruce", *ctx);

  module->setDataLayout(jit->getDataLayout());
  module->setTargetTriple(jit->getTargetTriple());

  llvm::IRBuilder<> builder(*ctx);

  auto *ptrT = builder.getPtrTy();
  auto *i32T = builder.getInt32Ty();
  auto *i64T = builder.getInt64Ty();

  auto *fnT = llvm::FunctionType::get(i32T, {ptrT, ptrT, i32T, i32T, i64T},
                                      /*isVarArg=*/false);

  auto *fn = llvm::Function::Create(fnT, llvm::Function::ExternalLinkage,
                                    "launch_add", *module);

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", fn);

  builder.SetInsertPoint(entry);

  auto *launch = fn->getArg(0);
  auto *kernel = fn->getArg(1);
  auto *a = fn->getArg(2);
  auto *rhs = fn->getArg(3);
  auto *result = fn->getArg(4);

  auto *aSlot = builder.CreateAlloca(i32T);
  auto *bSlot = builder.CreateAlloca(i32T);
  auto *resultSlot = builder.CreateAlloca(i64T);

  builder.CreateStore(a, aSlot);
  builder.CreateStore(rhs, bSlot);
  builder.CreateStore(result, resultSlot);

  auto *argsT = llvm::ArrayType::get(ptrT, 3);
  auto *args = builder.CreateAlloca(argsT);

  llvm::Value *slots[] = {aSlot, bSlot, resultSlot};

  for (unsigned i = 0; i < 3; ++i) {
    auto *slot = builder.CreateInBoundsGEP(
        argsT, args, {builder.getInt32(0), builder.getInt32(i)});
    builder.CreateStore(slots[i], slot);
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

  auto *status = builder.CreateCall(
      launchType, launch,
      {kernel, builder.getInt32(1), builder.getInt32(1), builder.getInt32(1),
       builder.getInt32(1), builder.getInt32(1), builder.getInt32(1),
       builder.getInt32(0), null, args, null});

  builder.CreateRet(status);

  module->print(llvm::outs(), nullptr);

  exitOnError(jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx))));

  auto address = exitOnError(jit->lookup("launch_add"));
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
  auto *i32T = b->getInt32Ty();
  auto *ptrT = b->getPtrTy(1);

  auto *fnT =
      llvm::FunctionType::get(b->getVoidTy(), {i32T, i32T, ptrT}, false);
  auto *fn = llvm::Function::Create(fnT, llvm::Function::ExternalLinkage, "add",
                                    *module);

  fn->setCallingConv(llvm::CallingConv::PTX_Kernel);

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", fn);
  b->SetInsertPoint(entry);

  auto *a = fn->getArg(0);
  auto *rhs = fn->getArg(1);
  auto *result = fn->getArg(2);

  auto *sum = b->CreateAdd(a, rhs);

  b->CreateStore(sum, result);
  b->CreateRetVoid();
}

std::string CodegenDevice::emitPTX() {
  genKernelFn();

  if (llvm::verifyModule(*module, &llvm::errs()))
    throw std::runtime_error("invalid device LLVM IR");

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
