#include "spruce/Spruce.h"
#include "adlet/tensor.hpp"

#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <vector>

int main() {
  spruce::init();

  llvm::ExitOnError exitOnError;
  spruce::CodegenHost host(exitOnError(llvm::orc::LLJITBuilder().create()));
  auto launcher = host.emitLaunchFn();
  if (!launcher || host.emitLaunchFn() != launcher) {
    std::cerr << "Repeated emission must return the same launcher\n";
    return 1;
  }

  const std::vector<int> shape{2, 2};
  spruce::InputTensor a("A", ""), b("B", "");
  a.adletTensor = std::make_shared<Tensor>(shape, a.name);
  b.adletTensor = std::make_shared<Tensor>(shape, b.name);
  spruce::Kernel kernel("ij,jk->ik", {a, b});
  kernel.compile();

  if (void *driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD)) {
    dlclose(driver);
    std::cerr << "CUDA driver was loaded before Kernel::run()\n";
    return 1;
  }
}
