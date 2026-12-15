if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The experimental HIP-to-XIR build currently supports Linux only")
endif()

set(HIPDNN_EP_XIR_SOURCE_DIR "" CACHE PATH "External XIR dialect source tree")
set(HIPDNN_EP_XIR_BINARY_DIR "" CACHE PATH "External XIR dialect build tree with matching LLVM/MLIR ABI")

foreach(required_file IN ITEMS
    "${HIPDNN_EP_XIR_SOURCE_DIR}/src/Dialect/xir/ir/xir_ops.hpp"
    "${HIPDNN_EP_XIR_BINARY_DIR}/src/Dialect/xir/ir/xir_ops.h.inc")
  if(NOT EXISTS "${required_file}")
    message(FATAL_ERROR
      "Missing XIR prerequisite: ${required_file}. Set HIPDNN_EP_XIR_SOURCE_DIR "
      "and HIPDNN_EP_XIR_BINARY_DIR to an external dialect built with the same "
      "LLVM/MLIR revision and ABI as HIP-EP.")
  endif()
endforeach()

find_library(HIPDNN_EP_XIR_LIBRARY NAMES XIRMLIR
  PATHS "${HIPDNN_EP_XIR_BINARY_DIR}/src/Dialect/xir/ir"
  NO_DEFAULT_PATH REQUIRED)

add_library(HipToXIRExternalDialect UNKNOWN IMPORTED)
set_target_properties(HipToXIRExternalDialect PROPERTIES
  IMPORTED_LOCATION "${HIPDNN_EP_XIR_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${HIPDNN_EP_XIR_SOURCE_DIR};${HIPDNN_EP_XIR_BINARY_DIR}"
)

add_library(HipToXIR STATIC
  HipToXIR.cpp
  HipToXIRUtils.cpp
  ConstantConversion.cpp
  ConvConversion.cpp
  PoolConversion.cpp
  ResizeConversion.cpp
  ElementwiseConversion.cpp
  ActivationConversion.cpp
  MatmulConversion.cpp
  NormalizationConversion.cpp
  ReductionConversion.cpp
  PadConversion.cpp
  ShapeConversion.cpp
  XirCanonicalization.cpp
  QdqConversion.cpp
  TransposeConversion.cpp
  ConcatConversion.cpp
)
target_link_libraries(HipToXIR PUBLIC
  HipDialectIR
  HipToXIRExternalDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRTensorDialect
  MLIRQuantDialect
  MLIRDestinationStyleOpInterface
  MLIRIR
  MLIRPass
  MLIRTransforms
)
set_target_properties(HipToXIR PROPERTIES FOLDER "mlir/Conversion")
