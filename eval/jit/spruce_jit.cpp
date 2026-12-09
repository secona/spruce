#include "../common/CommonSupport.h"
#include "spruce/Spruce.h"
#include "taco/cuda.h"

#include <chrono>
#include <iostream>

int main(int argc, char **argv) try {
  if (argc != 3) {
    std::cerr << "Usage: spruce-jit A.mtx WIDTH\n";
    return 2;
  }

  int width = spruce::eval::strToInt(argv[2]);

  // TACO prepares host tensors. Spruce owns the CUDA compilation being timed.
  taco::set_CUDA_codegen_enabled(false);
  if (taco::should_use_CUDA_unified_memory())
    taco::set_CUDA_unified_memory_enabled(false);

  spruce::init();

  spruce::Tensor a("A");
  a.read(argv[1]);

  spruce::Tensor b("B", {a.getSizes().at(1), width});
  b.fillDensely();

  spruce::Kernel kernel("ij,jk->ik", {a, b});
  std::vector<__half> result;

  // -- Time compilation
  const auto start = std::chrono::steady_clock::now();
  const auto compilation = kernel.compile();
  const auto end = std::chrono::steady_clock::now();

  // -- Calculating
  const double jitTotal =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
          .count();

  // -- Summarize
  for (const auto &[phase, milliseconds] : compilation.getEntries())
    std::cout << "spruce," << phase << ',' << milliseconds << '\n';
  std::cout << "spruce,spruce-total," << jitTotal << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
