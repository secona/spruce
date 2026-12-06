#include "spruce/TileTransfer.h"
#include "spruce/CUDA.h"

#include <limits>
#include <utility>

namespace spruce {

// -----------------------------------------------------------------------------
// DeviceTiles constructors
// -----------------------------------------------------------------------------

DeviceTiles::DeviceTiles(const TileSelection &selection)
    : DeviceTiles(selection.getTileElements(), selection.getTiles().size()) {}

DeviceTiles::DeviceTiles(size_t tileElements, size_t tileCount)
    : tileElements(tileElements) {
  if (!tileElements)
    throw std::invalid_argument("zero elements per tile");

  if (tileCount >
      std::numeric_limits<size_t>::max() / sizeof(__half) / tileElements)
    throw std::overflow_error("device tile buffer is too large");

  nElements = tileCount * tileElements;
  if (nElements)
    CHECK_CUDA(cuMemAlloc(&data, nElements * sizeof(__half)));
}

DeviceTiles::DeviceTiles(DeviceTiles &&other) noexcept
    : data(std::exchange(other.data, 0)), tileElements(other.tileElements),
      nElements(std::exchange(other.nElements, 0)) {}

// -----------------------------------------------------------------------------
// DeviceTiles destructors
// -----------------------------------------------------------------------------

DeviceTiles::~DeviceTiles() {
  // Free device memory when going out of scope.
  if (data)
    cuMemFree(data);
}

// -----------------------------------------------------------------------------
// DeviceTiles public functions
// -----------------------------------------------------------------------------

CUdeviceptr DeviceTiles::getTilePointer(size_t index) const {
  if (index >= nElements / tileElements)
    throw std::out_of_range("device tile index out of range");
  return data + index * tileElements * sizeof(__half);
}

void DeviceTiles::upload(llvm::ArrayRef<__half> packed) {
  if (packed.size() != nElements)
    throw std::invalid_argument("packed tile buffer size mismatch");
  if (nElements)
    CHECK_CUDA(cuMemcpyHtoD(/*dstDevice=*/data, /*srcHost=*/packed.data(),
                            /*ByteCount=*/nElements * sizeof(__half)));
}

void DeviceTiles::download(llvm::MutableArrayRef<__half> packed) const {
  if (packed.size() != nElements)
    throw std::invalid_argument("packed tile buffer size mismatch");
  if (nElements)
    CHECK_CUDA(cuMemcpyDtoH(/*dstHost=*/packed.data(), /*srcDevice=*/data,
                            /*ByteCount=*/nElements * sizeof(__half)));
}

} // namespace spruce
