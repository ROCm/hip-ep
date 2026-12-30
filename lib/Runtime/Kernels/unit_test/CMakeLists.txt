##
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
##

# Package-facing standalone HIP kernel unit tests. Keeping this file beside
# the leaf sources makes unit_test/ the single test entry.
#
# Built when BUILD_HIP_KERNEL_UNIT_TESTS is ON (the default), on Windows with
# the real runtime. lib/Runtime/Kernels/CMakeLists.txt adds this directory, so
# hip::host and the hip_utils.cmake variables are in scope here. Outputs:
# bin/kernel-tests/<arch>/hipdnn-kernel-ut-*.exe plus the bin/hipdnn-kernel-ut
# entry point that runs every leaf for the live GPU arch.
#
# Each target compiles only its leaf-specific host driver. GPU implementations
# are compiled once in custom_kernels_<arch> and dynamically linked by every
# test executable, so no test executable embeds a duplicate kernel fatbin or
# autotune-LUT resolver.
if(NOT WIN32)
  message(STATUS "Kernel package unit-test executables are Windows-only; skipping")
  return()
endif()

# The leaves convert fp16 <-> fp32 on the host, which clang lowers to
# compiler-rt calls (__extendhfsf2 / __truncsfhf2). hip::host carries
# clang_rt.builtins only when HIP_CXX_COMPILER is clang, and here it is MSVC,
# so ask hipcc for the library the way hip-config-amd.cmake asks clang.
execute_process(
  COMMAND ${CMAKE_COMMAND} -E env HIPCC_VERBOSE=0 ${HIPCC_ENV}
          ${HIPCC_EXECUTABLE} -print-libgcc-file-name --rtlib=compiler-rt
  OUTPUT_VARIABLE _kernel_ut_clang_rt
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _kernel_ut_clang_rt_result
)
file(TO_CMAKE_PATH "${_kernel_ut_clang_rt}" _kernel_ut_clang_rt)
if(NOT _kernel_ut_clang_rt_result EQUAL 0 OR NOT EXISTS "${_kernel_ut_clang_rt}")
  message(FATAL_ERROR
    "Kernel package UTs need clang_rt.builtins, but ${HIPCC_EXECUTABLE} "
    "-print-libgcc-file-name returned '${_kernel_ut_clang_rt}'")
endif()

function(add_kernel_package_ut arch executable_name source_file)
  set(kernel_target custom_kernels_${arch})
  if(NOT TARGET ${kernel_target})
    message(FATAL_ERROR
      "Kernel package UT ${executable_name} requires target ${kernel_target}")
  endif()

  # On Windows hip_add_executable compiles the sources with a hipcc custom
  # command, so defines and include paths must go through its own
  # COMPILE_OPTIONS / INCLUDE_DIRECTORIES; target_compile_definitions and
  # target_include_directories would never reach hipcc.
  set(ut_includes ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include)
  set(ut_options
    -O3
    -std=c++17
    -Wno-c23-extensions
    -DHIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS=1
  )
  if(source_file MATCHES "^gqa/")
    # The GQA leaves exercise the production lookup-only entry points, as
    # real/gqa.cpp does for both the fp16 and the int8 KV cache. Their resolver
    # and LUT blobs stay in custom_kernels_<arch>; the source guard suppresses
    # the old per-executable #embed payload.
    list(APPEND ut_options -DHIPDNN_LUT_LINKED_EXTERNALLY=1)
    list(APPEND ut_includes ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa)
  endif()
  if(source_file MATCHES "^gemm/")
    list(APPEND ut_includes ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gemm)
  endif()

  if(source_file MATCHES "^paged_attention/")
    # Page host drivers use the production resolver and geometry helpers from
    # custom_kernels_<arch>, including the registry embedded in that library.
    list(APPEND ut_includes ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/paged_attention)
  endif()

  if(source_file MATCHES "^dynamic_sparse_attention/")
    list(APPEND ut_includes
      ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/sparse_paged_attention)
  endif()

  if(source_file MATCHES "^qmoe/")
    list(APPEND ut_includes ${CMAKE_SOURCE_DIR}/lib/Runtime/real ${CMAKE_SOURCE_DIR}/include
      ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/matmul_nbits)
  endif()

  set(target ${executable_name}-${arch})
  # hipcc custom commands do not inherit the C++ compiler's header dependency
  # scanner. Bind the shared UT policy/profile/context explicitly so a header
  # edit cannot leave a previously compiled leaf executable in the package.
  file(GLOB _ut_common_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h")
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/${source_file}
    PROPERTIES OBJECT_DEPENDS "${_ut_common_headers}")
  if(source_file MATCHES "^qmoe/")
    # The wrapper is ordinary host C++; only the stream gate needs HIP mode.
    get_filename_component(_qmoe_leaf "${source_file}" DIRECTORY)
    hip_add_executable(${target}
      ${CMAKE_CURRENT_SOURCE_DIR}/${_qmoe_leaf}/timing_gate.hip
      INCLUDE_DIRECTORIES ${ut_includes}
      COMPILE_OPTIONS ${ut_options}
      LINK_LIBRARIES ${kernel_target} ${_kernel_ut_clang_rt}
      OFFLOAD_ARCHS ${arch})
    set(_qmoe_host_obj "${CMAKE_CURRENT_BINARY_DIR}/${target}-$<CONFIG>-host.obj")
    set(_qmoe_include_flags)
    foreach(_dir IN LISTS ut_includes)
      list(APPEND _qmoe_include_flags "-I${_dir}")
    endforeach()
    file(GLOB_RECURSE _qmoe_runtime_headers CONFIGURE_DEPENDS
      "${CMAKE_SOURCE_DIR}/lib/Runtime/*.h")
    add_custom_command(OUTPUT "${_qmoe_host_obj}"
      COMMAND ${CMAKE_COMMAND} -E env ${HIPCC_ENV} ${HIPCC_EXECUTABLE}
        -c -x c++ -I${HIP_PATH}/include -D__HIP_PLATFORM_AMD__=1 ${CMAKE_CURRENT_SOURCE_DIR}/${source_file}
        -o "${_qmoe_host_obj}" ${ut_options} ${_qmoe_include_flags}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${source_file} ${_ut_common_headers}
        ${_qmoe_runtime_headers} ${CMAKE_SOURCE_DIR}/lib/Runtime/real/qmoe.cpp
        ${CMAKE_SOURCE_DIR}/include/hip/qmoe_abi.h
      VERBATIM COMMAND_EXPAND_LISTS)
    target_sources(${target} PRIVATE "${_qmoe_host_obj}")
  else()
  hip_add_executable(${target}
    ${CMAKE_CURRENT_SOURCE_DIR}/${source_file}
    INCLUDE_DIRECTORIES
      ${ut_includes}
    COMPILE_OPTIONS
      ${ut_options}
    LINK_LIBRARIES
      ${kernel_target}
      ${_kernel_ut_clang_rt}
    OFFLOAD_ARCHS
      ${arch}
  )
  endif()
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME ${executable_name}
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/kernel-tests/${arch}
    FOLDER "kernel-package-tests"
  )
  list(APPEND KERNEL_PACKAGE_UT_TARGETS ${target})
  set(KERNEL_PACKAGE_UT_TARGETS ${KERNEL_PACKAGE_UT_TARGETS} PARENT_SCOPE)

  install(TARGETS ${target}
    RUNTIME DESTINATION bin/kernel-tests/${arch}
  )

  if(BUILD_TESTING)
    string(REPLACE "-" "_" ctest_name ${target})
    add_test(NAME ${ctest_name} COMMAND $<TARGET_FILE:${target}>)
    set_tests_properties(${ctest_name} PROPERTIES
      WORKING_DIRECTORY $<TARGET_FILE_DIR:${kernel_target}>
      LABELS "gpu;kernel-ut;${arch}"
    )
  endif()
endfunction()

foreach(_arch IN LISTS HIP_ARCHITECTURES)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-dynamic-sparse-attention-paged-xfp16-wfp16-yfp16
    dynamic_sparse_attention/paged/Xfp16_Wfp16_Yfp16/test_dynamic_sparse_attention.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-paged-attention-decode-xfp16-wfp16-yfp16
    paged_attention/decode/Xfp16_Wfp16_Yfp16/test_paged_attention.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-paged-attention-decode-xfp32-wfp16-yfp16-mrope
    paged_attention/decode/Xfp32_Wfp16_Yfp16_mrope/test_paged_attention.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-paged-attention-prefill-xfp16-wfp16-yfp16
    paged_attention/prefill/Xfp16_Wfp16_Yfp16/test_paged_attention.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-paged-attention-prefill-xfp32-wfp16-yfp16-mrope
    paged_attention/prefill/Xfp32_Wfp16_Yfp16_mrope/test_paged_attention.cpp)
  if(HIP_EP_RING_ENABLED AND (_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic"))
    add_kernel_package_ut(${_arch}
      hipdnn-kernel-ut-gqa-ring-xfp16-wfp16-yfp16
      gqa/ring/Xfp16_Wfp16_Yfp16/test_gqa_ring.cpp)
  endif()
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemm-xfp16-wfp16-yfp16
    gemm/Xfp16_Wfp16_Yfp16/test_gemm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemm-xbf16-wbf16-ybf16
    gemm/Xbf16_Wbf16_Ybf16/test_gemm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemm-xfp16-wfp16-yfp32
    gemm/Xfp16_Wfp16_Yfp32/test_gemm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemm-xbf16-wbf16-yfp32
    gemm/Xbf16_Wbf16_Yfp32/test_gemm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemm-xfp32-wfp32-yfp32
    gemm/Xfp32_Wfp32_Yfp32/test_gemm.cpp)
  if(HIP_EP_KV_PARETO_ENABLED AND (_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic"))
    add_kernel_package_ut(${_arch}
      hipdnn-kernel-ut-gqa-kv-pareto-xfp16-wi8-yfp16
      gqa/kv_pareto/Xfp16_Wi8_Yfp16/test_gqa_kv_pareto.cpp)
  endif()
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp16-wu2-yfp16
    matmul_nbits/Xfp16_Wu2_Yfp16/test_matmul_nbits_u2.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp16-wu3-yfp16
    matmul_nbits/Xfp16_Wu3_Yfp16/test_matmul_nbits_u3.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp16-wu4-yfp16
    matmul_nbits/Xfp16_Wu4_Yfp16/test_matmul_nbits.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp16-wi8-yfp16
    matmul_nbits/Xfp16_Wi8_Yfp16/test_matmul_nbits_i8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp32-wu2-yfp32
    matmul_nbits/Xfp32_Wu2_Yfp32/test_matmul_nbits_u2.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp32-wu3-yfp32
    matmul_nbits/Xfp32_Wu3_Yfp32/test_matmul_nbits_u3.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp32-wu4-yfp32
    matmul_nbits/Xfp32_Wu4_Yfp32/test_matmul_nbits.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-matmul-nbits-xfp32-wi8-yfp32
    matmul_nbits/Xfp32_Wi8_Yfp32/test_matmul_nbits_i8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gqa-decode-xfp16-wfp16-yfp16
    gqa/decode/Xfp16_Wfp16_Yfp16/test_gqa_decode.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gqa-decode-xfp16-wi8-yfp16
    gqa/decode/Xfp16_Wi8_Yfp16/test_gqa_decode_i8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gqa-prefill-xfp16-wfp16-yfp16
    gqa/prefill/Xfp16_Wfp16_Yfp16/test_gqa_prefill.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gqa-prefill-xfp16-wi8-yfp16
    gqa/prefill/Xfp16_Wi8_Yfp16/test_gqa_prefill_i8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-qmoe-xfp16-wu4-yfp16
    qmoe/Xfp16_Wu4_Yfp16/test_qmoe.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-qmoe-ragged-mm-xfp16-wu4-yfp16
    qmoe_ragged_mm/Xfp16_Wu4_Yfp16/test_qmoe_ragged_mm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-qmoe-ragged-mm-xfp16-wu2-yfp16
    qmoe_ragged_mm/Xfp16_Wu2_Yfp16/test_qmoe_ragged_mm_u2.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gather-block-quantized-xi64-wu4-yfp16
    gather_block_quantized/Xi64_Wu4_Yfp16/test_gather_block_quantized_u4.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gather-block-quantized-xi64-wu8-yfp16
    gather_block_quantized/Xi64_Wu8_Yfp16/test_gather_block_quantized_u8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gather-block-quantized-xi64-wfp8-yfp16
    gather_block_quantized/Xi64_Wfp8_Yfp16/test_gather_block_quantized_fp8.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-cast-xany-yany-bf16
    cast/Xany_Yany_bf16/test_cast.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-cast-xfp32-yfp64
    cast/Xfp32_Yfp64/test_cast.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemv-xfp16-wfp16-yfp16
    gemv/Xfp16_Wfp16_Yfp16/test_gemv.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-gemv-xfp32-wfp32-yfp32
    gemv/Xfp32_Wfp32_Yfp32/test_gemv.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-div-xbf16-wbf16-ybf16
    div/Xbf16_Wbf16_Ybf16/test_div.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-elementwise-binary-xfp64-wfp64-yfp64
    elementwise_binary/Xfp64_Wfp64_Yfp64/test_elementwise_binary.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-rope-xfp16-wfp16-yfp16
    rope/Xfp16_Wfp16_Yfp16/test_rope.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-group-norm-xfp16-wfp16-yfp16
    group_norm/Xfp16_Wfp16_Yfp16/test_group_norm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-group-norm-xbf16-wbf16-ybf16
    group_norm/Xbf16_Wbf16_Ybf16/test_group_norm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-group-norm-xfp32-wfp32-yfp32
    group_norm/Xfp32_Wfp32_Yfp32/test_group_norm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-group-norm-xfp64-wfp64-yfp64
    group_norm/Xfp64_Wfp64_Yfp64/test_group_norm.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-conv-xfp16-wfp16-yfp16
    conv/Xfp16_Wfp16_Yfp16/test_conv.cpp)
  add_kernel_package_ut(${_arch}
    hipdnn-kernel-ut-winograd-conv-xfp16-wfp16-yfp16
    winograd_conv/Xfp16_Wfp16_Yfp16/test_winograd_conv.cpp)
endforeach()

# One package-facing entry point finds the live GPU arch, invokes every leaf
# executable, and aggregates their per-case rows into bin/out/results.csv.
list(GET HIP_ARCHITECTURES 0 _kernel_ut_primary_arch)
hip_add_executable(hipdnn-kernel-ut
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel_ut_main.cpp
  COMPILE_OPTIONS
    -O3
    -std=c++17
    -DHIP_EP_RING_ENABLED=${HIP_EP_RING_ENABLED}
    -DHIP_EP_KV_PARETO_ENABLED=${HIP_EP_KV_PARETO_ENABLED}
  OFFLOAD_ARCHS
    ${_kernel_ut_primary_arch}
)
add_dependencies(hipdnn-kernel-ut ${KERNEL_PACKAGE_UT_TARGETS})
set_target_properties(hipdnn-kernel-ut PROPERTIES
  OUTPUT_NAME hipdnn-kernel-ut
  FOLDER "kernel-package-tests"
)
install(TARGETS hipdnn-kernel-ut RUNTIME DESTINATION bin)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/ut_interface.json
              ${CMAKE_CURRENT_SOURCE_DIR}/common/ut_interface.py
        DESTINATION bin/kernel-tests)
