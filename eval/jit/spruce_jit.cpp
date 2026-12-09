#include "../common/CommonSupport.h"
#include "spruce/Spruce.h"
#include "taco/cuda.h"

#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace spruce::eval;

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

int main(int argc, char **argv) try {
  if (argc != 3) {
    std::cerr << "Usage: spruce-jit A.mtx WIDTH\n";
    return 2;
  }

  int width = 0;
  const std::string_view argument = argv[2];
  const auto end = argument.data() + argument.size();
  const auto [ptr, error] = std::from_chars(argument.data(), end, width);
  if (error != std::errc{} || ptr != end || width <= 0)
    throw std::invalid_argument("SpMM width must be a positive integer");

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
  const auto compileStart = Clock::now();
  const auto compilation = kernel.compile();
  const auto runStart = Clock::now();

  // -- Time execution
  {
    auto guard = kernel.makeCtxCurrent();
    kernel.upload();
    kernel.launch();
    kernel.download();
    kernel.unpack(result);
  }
  const auto runEnd = Clock::now();

  // -- Calculating
  const double jitTotal = Milliseconds(runStart - compileStart).count();
  const double runTotal = Milliseconds(runEnd - runStart).count();

  // -- Summarize into BenchmarkResults
  BenchmarkResults timings;
  for (const auto &[phase, milliseconds] : compilation.getEntries())
    timings.add(phase, milliseconds);
  timings.add("jit-total", jitTotal);
  timings.add("run-total", runTotal);
  timings.add("jit-pct", 100.0 * jitTotal / (jitTotal + runTotal));
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
