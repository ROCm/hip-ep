##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Loom backend tests.

# The tests below need the Loom toolchain package.
if(HIP_EP_ENABLE_LOOM)
  # Host launch lowering of the boolean operations hip-loom-prepare exports.
  add_executable(test-loom-host-launch test_loom_host_launch.cpp)
  target_include_directories(test-loom-host-launch PRIVATE
    "${PROJECT_SOURCE_DIR}/lib/Loom/Core")
  target_link_libraries(test-loom-host-launch PRIVATE HipLoom MLIRLLVMDialect
    MLIRExecutionEngine MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation)
  add_test(NAME Loom.HostLaunchLowering COMMAND test-loom-host-launch)
endif()
