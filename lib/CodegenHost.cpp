#include "spruce/CodegenHost.h"

#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <utility>

namespace spruce {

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

} // namespace spruce
