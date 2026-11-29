#include "spruce/Utils/SparsityBitset.h"

#include <algorithm>

namespace spruce {

std::vector<int64_t> chunkBitsToWordsArray(const ::SparsityVector &mask,
                                           int extent) {
  std::vector<int64_t> out;

  const size_t numChunks = (extent + chunkSize - 1) / chunkSize;
  for (size_t c = 0; c < numChunks; c++) {
    const size_t offset = c * chunkSize;
    const size_t numBits = std::min<size_t>(chunkSize, extent - offset);

    uint64_t bits = 0;
    for (size_t i = 0; i < numBits; i++) {
      if (mask.test(offset + i))
        bits |= uint64_t{1} << i;
    }

    out.push_back(bits);
  }

  return out;
}

} // namespace spruce
