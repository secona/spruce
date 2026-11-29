#ifndef SPRUCE_UTILS_SPARSITYBITSET_H
#define SPRUCE_UTILS_SPARSITYBITSET_H

#include "adlet/utils.hpp"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/Bitset.h"

#include <cstdint>
#include <vector>

namespace spruce {

constexpr std::int64_t chunkSize = 64;

/// Turns a SparsityVector into an array of 64-bit integers.
/// The 64 least-significant bits form words[0]. Each successive word
/// takes the next 64 bits toward the most-significant end.
///
/// Example with an extent of 256 bits.
/// \code{.txt}
///   MSB                                                             LSB
///   | -- 64 bits -- | -- 64 bits -- | -- 64 bits -- | -- 64 bits -- |
///           |               |               |               |
///           v               v               v               v
///        words[3]        words[2]        words[1]        words[0]
/// \endcode
std::vector<int64_t> chunkBitsToWordsArray(const ::SparsityVector &mask,
                                           int extent);

/// Reconstructs a 2048-bit bitset from an array of 64-bit words.
/// words[0] supplies the 64 least-significant bits. Each successive word
/// fills the next 64 bits toward the most-significant end. Missing high words
/// are filled with zeros.
///
/// The low 256 bits for an array of four words.
/// \code{.txt}
///   MSB                                                             LSB
///   | -- 64 bits -- | -- 64 bits -- | -- 64 bits -- | -- 64 bits -- |
///           ^               ^               ^               ^
///           |               |               |               |
///        words[3]        words[2]        words[1]        words[0]
/// \endcode
llvm::Bitset<2048> unpackWordsToBitset(llvm::ArrayRef<int64_t> words);

} // namespace spruce

#endif // SPRUCE_UTILS_SPARSITYBITSET_H
