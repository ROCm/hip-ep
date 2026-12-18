##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# The fp32 GEMV, packed-weight (products and rows), Q8_1, routing, state-row,
# token-major GQA, gated delta rule and selective scan kernels of
# custom_kernels_<arch> against host references, on a gfx1151 GPU (exit 77: no
# such GPU, skipped).
# Each slice a gfx1151 loads is tested: its own and the gfx11-generic one
# release builds ship.

include("${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/cmake/hip_utils.cmake")

# The tests convert fp16 <-> fp32 on the host, which clang lowers to
# compiler-rt calls (__extendhfsf2 / __truncsfhf2). On Windows the link is
# MSVC's, so ask hipcc for clang_rt.builtins as lib/Runtime/Kernels/unit_test
# does.
set(_custom_kernels_test_clang_rt "")
if(WIN32)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env HIPCC_VERBOSE=0 ${HIPCC_ENV}
            ${HIPCC_EXECUTABLE} -print-libgcc-file-name --rtlib=compiler-rt
    OUTPUT_VARIABLE _custom_kernels_test_clang_rt
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _custom_kernels_test_clang_rt_result
  )
  file(TO_CMAKE_PATH "${_custom_kernels_test_clang_rt}"
       _custom_kernels_test_clang_rt)
  if(NOT _custom_kernels_test_clang_rt_result EQUAL 0
     OR NOT EXISTS "${_custom_kernels_test_clang_rt}")
    message(FATAL_ERROR
      "Custom-kernel GPU tests need clang_rt.builtins, but ${HIPCC_EXECUTABLE} "
      "-print-libgcc-file-name returned '${_custom_kernels_test_clang_rt}'")
  endif()
endif()

foreach(arch IN ITEMS gfx1151 gfx11-generic)
  if(NOT "${arch}" IN_LIST HIP_ARCHITECTURES OR NOT TARGET custom_kernels_${arch})
    continue()
  endif()
  foreach(source IN ITEMS
      gated_delta_net_ggml_test.hip
      gather_rows_window_test.hip
      kquant_get_rows_test.hip
      gemv_f32_test.hip
      hyper_connection_q8_1_test.hip
      ggml_dense_test.hip
      kquant_matmul_test.hip
      kquant_parts_test.hip
      kquant_mul_mat_id_test.hip
      kquant_q8_output_test.hip
      kquant_small_block_test.hip
      kquant_swiglu_test.hip
      quantize_q8_1_row_scaled_test.hip
      quantize_q8_1_prologue_test.hip
      row_program_test.hip
      set_rows_test.hip
      moe_route_test.hip
      mha_flash_prefill_test.hip
      skip_rms_norm_q8_1_test.hip
      ssm_conv_ggml_test.hip
      ssm_scan_test.hip
      sparse_attention_test.hip
      strided_gather_test.hip
      token_major_gqa_test.hip)
    get_filename_component(name "${source}" NAME_WE)
    set(target "${name}-${arch}")
    # hipcc defaults to C++14 on Windows, where MSVC's STL then hides the
    # C++17 library (std::clamp, ...) these tests use.
    hip_add_executable(${target} ${source} KQuantReference.cpp
      INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/include"
        "${PROJECT_SOURCE_DIR}/include"
      COMPILE_OPTIONS -std=c++17
      LINK_LIBRARIES
        custom_kernels_${arch}
        ${_custom_kernels_test_clang_rt}
      OFFLOAD_ARCHS ${arch})
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES
      LABELS "gpu;custom-kernels-gpu"
      RUN_SERIAL TRUE
      SKIP_RETURN_CODE 77)
    set_target_properties(${target} PROPERTIES FOLDER "runtime-tests")
    if(name STREQUAL "kquant_swiglu_test" OR name STREQUAL "kquant_parts_test")
      # The fused decode kernels explicitly on, whatever the caller's setting.
      set_tests_properties(${target} PROPERTIES
        ENVIRONMENT "HIPEP_KQUANT_PARTS_FUSE=1")
      # The launches the fused decode kernels replace.
      add_test(NAME ${target}-unfused COMMAND ${target})
      set_tests_properties(${target}-unfused PROPERTIES
        ENVIRONMENT "HIPEP_KQUANT_PARTS_FUSE=0"
        LABELS "gpu;custom-kernels-gpu"
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77)
    endif()
  endforeach()
endforeach()
