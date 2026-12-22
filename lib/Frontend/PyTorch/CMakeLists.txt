##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_subdirectory(TorchMLIR)
add_subdirectory(Conversion/TorchToHip)

if(BUILD_MOCK_RUNTIME)
  return()
endif()

# The frontend queries the device and loads kernels through the HIP host API;
# without it requireHipDevice always fails and no graph can be compiled.
if(NOT HIPDNN_EP_LINK_HIP_HOST)
  message(FATAL_ERROR
    "HIPDNN_EP_BUILD_PYTORCH requires HIPDNN_EP_LINK_HIP_HOST=ON "
    "(the frontend selects the HIP device and loads per-arch kernels).")
endif()

# PyTorch has its own compiler entry and C ABI. The bitcode loader and
# generated model runtime are shared with the other frontends.
find_package(hip CONFIG REQUIRED)
add_library(hipep_pytorch SHARED Backend.cpp)
add_dependencies(hipep_pytorch HipDialectIncGen HipTypesIncGen HipOpsIncGen
  HipPassesIncGen HipSchemas)
target_compile_features(hipep_pytorch PRIVATE cxx_std_17)
# HIPDNN_EP_RT_NO_EXPORT: the TLS stream accessors come from the static
# hipdnn-ep-tls and must not be re-exported from this library.
target_compile_definitions(hipep_pytorch PRIVATE HIPEP_PYTORCH_BUILD
  HIPDNN_EP_RT_NO_EXPORT)
target_include_directories(hipep_pytorch PRIVATE
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/include"
  "${PROJECT_SOURCE_DIR}/backend-mlir-compiler/custom-op-mlir/src"
  "${CMAKE_BINARY_DIR}/include"
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS})
target_link_libraries(hipep_pytorch PRIVATE
  HipTorchToHip LibHipCompiler HipSchemasLib MLIRParser MLIRLLVMToLLVMIRTranslation
  morphizen-custom-op-mlir morphizen::foundation hipdnn-ep-tls hip::host)
hip_link_rocmlir_closure(hipep_pytorch)
set_target_properties(hipep_pytorch PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  INSTALL_RPATH "$ORIGIN")

# The JIT resolves these from the native library's directory at runtime, so
# co-locate a copy beside hipep_pytorch (the kernel targets emit elsewhere in
# the build tree). copy_if_different is a no-op when the directories coincide.
if(HIPDNN_EP_LOAD_KERNEL_DLLS)
  foreach(arch IN LISTS HIP_ARCHITECTURES)
    if(TARGET custom_kernels_${arch})
      add_custom_target(hipep_pytorch_copy_kernels_${arch}
        COMMAND ${CMAKE_COMMAND} -E make_directory
          "$<TARGET_FILE_DIR:hipep_pytorch>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:custom_kernels_${arch}>"
          "$<TARGET_FILE_DIR:hipep_pytorch>"
        DEPENDS custom_kernels_${arch}
        VERBATIM)
      add_dependencies(hipep_pytorch hipep_pytorch_copy_kernels_${arch})
    endif()
  endforeach()
endif()

if(UNIX AND NOT APPLE)
  target_link_options(hipep_pytorch PRIVATE
    "LINKER:--exclude-libs,ALL" "LINKER:-Bsymbolic"
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
  set_property(TARGET hipep_pytorch APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endif()

# ARCHIVE installs the Windows import library that consumers of the dllimport
# header link against.
install(TARGETS hipep_pytorch
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib)
install(FILES "${PROJECT_SOURCE_DIR}/include/hip-c/pytorch_backend.h"
  DESTINATION include/hip-c)
