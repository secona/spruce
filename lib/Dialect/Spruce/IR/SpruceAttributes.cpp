#include "spruce/Dialect/Spruce/IR/SpruceAttributes.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Utils/SparsityBitset.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#define GET_ATTRDEF_CLASSES
#include "spruce/Dialect/Spruce/IR/SpruceAttributes.cpp.inc"

llvm::Bitset<2048> mlir::spruce::DimMaskAttr::getBitsetMap() {
  return ::spruce::unpackWordsToBitset(getWords().asArrayRef());
}

void mlir::spruce::SpruceDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "spruce/Dialect/Spruce/IR/SpruceAttributes.cpp.inc"
      >();
}
