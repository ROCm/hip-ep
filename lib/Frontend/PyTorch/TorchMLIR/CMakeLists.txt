##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

set(_torch_mlir_tree "torch-mlir-${DEP_HASH_torch_mlir}")

set(HIPDNN_EP_TORCH_MLIR_ARCHIVE "" CACHE FILEPATH
  "Local copy of the pinned torch-mlir source archive")
if(HIPDNN_EP_TORCH_MLIR_ARCHIVE)
  set(_torch_mlir_archive "${HIPDNN_EP_TORCH_MLIR_ARCHIVE}")
  file(SHA256 "${_torch_mlir_archive}" _torch_mlir_archive_hash)
  if(NOT _torch_mlir_archive_hash STREQUAL DEP_SHA256_torch_mlir)
    message(FATAL_ERROR "HIPDNN_EP_TORCH_MLIR_ARCHIVE does not match ${_torch_mlir_tree}")
  endif()
else()
  set(_torch_mlir_archive "${CMAKE_CURRENT_BINARY_DIR}/${_torch_mlir_tree}.tar.gz")
  file(DOWNLOAD
    "${DEP_URL_torch_mlir}/${DEP_HASH_torch_mlir}"
    "${_torch_mlir_archive}"
    EXPECTED_HASH "SHA256=${DEP_SHA256_torch_mlir}"
    TIMEOUT 120
    TLS_VERIFY ON
  )
endif()

set(TORCH_MLIR_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/src/${_torch_mlir_tree}")
set(TORCH_MLIR_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_torch_mlir_headers "include/torch-mlir/Dialect/Torch")
set(_torch_mlir_library "lib/Dialect/Torch")
if(NOT EXISTS "${TORCH_MLIR_SOURCE_DIR}/.native-extracted")
  file(ARCHIVE_EXTRACT
    INPUT "${_torch_mlir_archive}"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/src"
    PATTERNS
      "${_torch_mlir_tree}/${_torch_mlir_headers}/IR/*"
      "${_torch_mlir_tree}/${_torch_mlir_headers}/Utils/*"
      "${_torch_mlir_tree}/${_torch_mlir_library}/IR/*"
      "${_torch_mlir_tree}/${_torch_mlir_library}/Utils/*"
      "${_torch_mlir_tree}/LICENSE"
  )
  file(TOUCH "${TORCH_MLIR_SOURCE_DIR}/.native-extracted")
endif()

# Use the upstream dialect's CMake files with hip-ep's existing MLIR targets
# and TableGen executable. Only the native Torch dialect subtree is included.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(MLIR_BINARY_DIR "${TORCH_MLIR_BINARY_DIR}")
include_directories("${TORCH_MLIR_SOURCE_DIR}/include")
if(MSVC)
  add_compile_options(/bigobj)
  add_compile_definitions(_USE_MATH_DEFINES)
endif()

function(torch_mlir_target_includes target)
  target_include_directories(${target} PUBLIC
    "$<BUILD_INTERFACE:${TORCH_MLIR_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${TORCH_MLIR_BINARY_DIR}/include>"
  )
endfunction()

add_subdirectory("${TORCH_MLIR_SOURCE_DIR}/${_torch_mlir_headers}/IR"
  "${TORCH_MLIR_BINARY_DIR}/${_torch_mlir_headers}/IR" EXCLUDE_FROM_ALL)
add_subdirectory("${TORCH_MLIR_SOURCE_DIR}/${_torch_mlir_library}/IR"
  "${TORCH_MLIR_BINARY_DIR}/${_torch_mlir_library}/IR" EXCLUDE_FROM_ALL)

# The Torch IR verifiers use the quantized dtype helpers in this library.
add_subdirectory("${TORCH_MLIR_SOURCE_DIR}/${_torch_mlir_library}/Utils"
  "${TORCH_MLIR_BINARY_DIR}/${_torch_mlir_library}/Utils" EXCLUDE_FROM_ALL)
