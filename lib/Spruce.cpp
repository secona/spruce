#include "spruce/Spruce.h"
#include "llvm/Support/TargetSelect.h"

namespace spruce {

void init() {
  static const bool initialized = [] {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    return true;
  }();

  (void)initialized;
}

} // namespace spruce
