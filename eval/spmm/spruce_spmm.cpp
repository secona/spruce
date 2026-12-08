#include "../common/SpruceBenchmark.h"
#include "Common.h"
#include "spruce/Spruce.h"

#include <cstdlib>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", true);
  if (options.help)
    return 0;
  const auto [path, width] = options.paths;
  const int n = spmmWidth(width);
  if (options.jit && setenv("CUDA_CACHE_DISABLE", "1", 1) != 0)
    throw std::runtime_error("failed to disable the CUDA JIT cache");

  spruce::Tensor a("A");
  a.read(path);
  if (a.getSizes().size() != 2)
    throw std::invalid_argument("SpMM requires a matrix");
  const int m = a.getSizes()[0];
  const int k = a.getSizes()[1];
  if (m <= 0 || k <= 0)
    throw std::invalid_argument("A must have positive dimensions");

  spruce::Tensor b("B", {k, n});
  auto dense = b.getData();
  for (int row = 0; row < k; ++row)
    for (int col = 0; col < n; ++col)
      dense.insert({row, col}, denseRhsValue(row, col));
  dense.pack();

  spruce::init();
  const spruce::TileSizes sizes;
  spruce::Kernel kernel("ij,jk->ik", {a, b}, sizes);
  const auto dimensions = "m=" + std::to_string(m) + " n=" + std::to_string(n) +
                          " k=" + std::to_string(k);
  std::cout << "operation=spmm " << dimensions << " tile=" << sizes.defaultSize
            << '\n';
  benchmarkSpruce(options, kernel, m, n, dimensions);

  const size_t tile = sizes.defaultSize;
  const size_t fullTiles = ((k + tile - 1) / tile) * ((n + tile - 1) / tile);
  const size_t packedBytes = kernel.getInputBytes(1);
  const size_t selectedTiles = packedBytes / (tile * tile * sizeof(__half));
  const auto bytes = kernel.getDeviceMemory();
  std::cout << "rhs_selected_tiles=" << selectedTiles
            << " rhs_full_tiles=" << fullTiles
            << " rhs_tile_fraction=" << double(selectedTiles) / fullTiles
            << " rhs_packed_bytes=" << packedBytes
            << " rhs_dense_bytes=" << size_t(k) * n * sizeof(__half)
            << " input_bytes=" << bytes.inputBytes
            << " output_bytes=" << bytes.outputBytes
            << " schedule_bytes=" << bytes.metadataBytes << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
