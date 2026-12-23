##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# The Loom packed-matmul launcher (wrap_packed_matmul) joins the model runtime
# bitcode in builds with HIP_EP_ENABLE_LOOM; included from lib/CMakeLists.txt
# before lib/Runtime.
list(APPEND HIP_EP_RUNTIME_COMPONENTS ../Loom/Runtime/packed_matmul.cpp)
list(APPEND HIP_EP_RUNTIME_COMPONENT_DEPENDS
  ${CMAKE_CURRENT_LIST_DIR}/Runtime/packed_matmul_image.h
  ${CMAKE_BINARY_DIR}/schemas/packed_matmul_image_generated.h
  ${CMAKE_CURRENT_LIST_DIR}/Runtime/PackedDeviceProfile.h
  ${CMAKE_CURRENT_LIST_DIR}/Runtime/PackedComputeUnits.h)
# On Linux the launcher reads the device's physical compute-unit count through
# ROCr; HIP on Windows has no ROCr.
if(NOT WIN32)
  list(APPEND HIP_EP_RUNTIME_LIBRARIES hsa-runtime64)
endif()
