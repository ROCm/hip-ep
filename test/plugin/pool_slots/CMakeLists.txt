##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Explicitly opt in via HIPDNN_EP_COMPILER_PLUGIN_PATHS and
# HIPDNN_EP_COMPILER_PLUGINS=pool_slots. Not part of the default pipeline.
add_library(hip_ep_pool_slots STATIC PoolSlots.cpp)
option(HIP_EP_TEST_POOL_SLOTS_PIPELINE "Run the pool-slot experiment in model tests" OFF)
if(HIP_EP_TEST_POOL_SLOTS_PIPELINE)
  target_compile_definitions(hip_ep_pool_slots PRIVATE HIP_EP_TEST_POOL_SLOTS_PIPELINE)
endif()
target_compile_features(hip_ep_pool_slots PRIVATE cxx_std_17)
set_target_properties(hip_ep_pool_slots PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(hip_ep_pool_slots PUBLIC
  HipDialectTransforms MLIRBufferizationTransforms MLIRFuncDialect
  MLIRMemRefDialect MLIRPass MLIRIR)
hipdnn_ep_compiler_plugin_register(PLUGIN_ID pool_slots TARGET hip_ep_pool_slots)
