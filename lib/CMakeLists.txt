##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_subdirectory(Support)
add_subdirectory(Dialect)
add_subdirectory(Conversion)
add_subdirectory(RocMlir)
# Runtime sources a compiler backend adds to the model runtime bitcode
# (lib/Runtime/CMakeLists.txt), relative to lib/Runtime, and the headers they
# depend on.
set(HIP_EP_RUNTIME_COMPONENTS "")
set(HIP_EP_RUNTIME_COMPONENT_DEPENDS "")
# Shared libraries those runtime sources call; the compiler links each model
# library against the ones present in its library directory.
set(HIP_EP_RUNTIME_LIBRARIES "")
if(HIP_EP_ENABLE_LOOM)
  include(Loom/RuntimeComponents.cmake)
endif()
add_subdirectory(Runtime)
add_subdirectory(Target/LLVM)
add_subdirectory(Compiler)
if(HIP_EP_ENABLE_LOOM)
  add_subdirectory(Loom)
endif()
add_subdirectory(CAPI)
