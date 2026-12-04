#include "spruce/Spruce.h"
#include "llvm/Support/TargetSelect.h"

namespace spruce {

void init() {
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
