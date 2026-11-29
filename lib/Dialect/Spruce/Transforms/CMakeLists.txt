add_mlir_library(SpruceTransforms
  AttachSparsity.cpp
  SpruceTileMma.cpp

  DEPENDS
  SpruceDialectIncGen
  SpruceTransformsIncGen

  LINK_LIBS PUBLIC
  SpruceDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms

  PRIVATE
  SpruceUtils
  MLIRLinalgDialect
)

if(TARGET obj.SpruceTransforms)
  target_link_libraries(obj.SpruceTransforms PRIVATE SpruceUtils)
endif()
