#include "spruce/Codegen.h"

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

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

Fn codegenHost(std::unique_ptr<llvm::orc::LLJIT> &jit) {
  llvm::ExitOnError exitOnError;

  auto ctx = std::make_unique<llvm::LLVMContext>();
  auto module = std::make_unique<llvm::Module>("spruce", *ctx);

  module->setDataLayout(jit->getDataLayout());
  module->setTargetTriple(jit->getTargetTriple());

  llvm::IRBuilder<> builder(*ctx);

  auto *i32T = builder.getInt32Ty();

  auto *functionT = llvm::FunctionType::get(i32T, {i32T, i32T}, false);

  auto *function = llvm::Function::Create(
      functionT, llvm::Function::ExternalLinkage, "add", *module);

  auto *entry = llvm::BasicBlock::Create(*ctx, "entry", function);

  builder.SetInsertPoint(entry);

  auto *a = function->getArg(0);
  auto *b = function->getArg(1);

  auto *result = builder.CreateAdd(a, b);

  builder.CreateRet(result);

  // module->print(llvm::outs(), nullptr);

  exitOnError(jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(ctx))));

  auto address = exitOnError(jit->lookup("add"));
  auto addFn = address.toPtr<int (*)(int, int)>();

  return addFn;
}

} // namespace spruce
