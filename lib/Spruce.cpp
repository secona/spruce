#include "spruce/Spruce.h"
#include "llvm/Support/TargetSelect.h"

namespace spruce {

void init() {
  static const bool initialized = [] {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
    return true;
  }();

  (void)initialized;
}

} // namespace spruce
