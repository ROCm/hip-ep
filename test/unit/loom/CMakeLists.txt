##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Loom backend tests. The Python schedule and registry checks need neither the
# Loom toolchain nor a GPU, so they run in every build; the C++ tests build only
# with HIP_EP_ENABLE_LOOM.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_loom_schedules "${PROJECT_SOURCE_DIR}/lib/Loom/Schedules")

# The format registry matches hip.matmul_packed's encodings and the recipes'
# decoder capabilities.
add_test(NAME Loom.FormatRegistry
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/format_registry.py"
          "${PROJECT_SOURCE_DIR}")

# The codebook bytes match the per-table hashes recorded with their GGML
# source (lib/Loom/Formats/extract_codebooks.py rebuilds them from it).
add_test(NAME Loom.Codebooks
  COMMAND "${Python3_EXECUTABLE}"
          "${PROJECT_SOURCE_DIR}/lib/Loom/Formats/extract_codebooks.py" --verify)

# Kernels, schedules and tables never name a format; they query the decoder
# capabilities in Formats/Recipes/quantization/ggml/capabilities.loom.
add_test(NAME Loom.FormatBlindRecipes
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/format_blind_recipes.py"
          "${PROJECT_SOURCE_DIR}")

add_test(NAME Loom.ScheduleInputs
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_inputs.py"
          "${_loom_schedules}/schedule_library.py")

add_test(NAME Loom.ScheduleInterpolate
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_interpolate_test.py"
          "${_loom_schedules}")

add_test(NAME Loom.ScheduleGenerator
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/schedule_generate_test.py"
          "${_loom_schedules}/schedule_generate.py")

# The decoder block layouts in the C++ registry; built only with
# HIP_EP_ENABLE_LOOM, so builds without the backend compile no Loom code.
if(HIP_EP_ENABLE_LOOM)
  add_executable(test-loom-decoder-layouts test_loom_decoder_layouts.cpp)
  target_compile_features(test-loom-decoder-layouts PRIVATE cxx_std_17)
  target_include_directories(test-loom-decoder-layouts PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/lib/Loom/Core"
    "${PROJECT_SOURCE_DIR}/lib/Loom/Formats"
    "${PROJECT_SOURCE_DIR}/lib/Loom/Ops/MatmulPacked/Compiler"
    ${LLVM_INCLUDE_DIRS})
  target_link_libraries(test-loom-decoder-layouts PRIVATE LLVMSupport)
  add_test(NAME Loom.DecoderLayouts COMMAND test-loom-decoder-layouts)
endif()

# The tests below need the Loom toolchain package.
if(HIP_EP_ENABLE_LOOM)
  # hip-loom-prepare on one small packed matmul from the packaged recipes.
  add_test(NAME Loom.PrepareTool
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/loom_prepare_tool.py"
            --package "${PROJECT_BINARY_DIR}/share/hip-ep/loom")

  # Host launch lowering of the boolean operations hip-loom-prepare exports.
  add_executable(test-loom-host-launch test_loom_host_launch.cpp)
  target_include_directories(test-loom-host-launch PRIVATE
    "${PROJECT_SOURCE_DIR}/lib/Loom/Core")
  target_link_libraries(test-loom-host-launch PRIVATE HipLoom MLIRLLVMDialect
    MLIRExecutionEngine MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation)
  add_test(NAME Loom.HostLaunchLowering COMMAND test-loom-host-launch)
endif()
