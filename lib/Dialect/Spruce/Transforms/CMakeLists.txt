add_mlir_library(SpruceTransforms
  SpruceTileMma.cpp
  SpruceAnnotateSparsity.cpp

  DEPENDS
  SpruceTransformsIncGen

  LINK_LIBS PUBLIC
  SpruceDialect
  MLIRArithDialect
  MLIRAsmParser
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
)
