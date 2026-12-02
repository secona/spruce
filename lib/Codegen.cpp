#include "spruce/Codegen.h"
#include "llvm/Support/TargetSelect.h"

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

} // namespace spruce
