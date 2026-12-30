##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

#=============================================================================
# MLIR dialect/pass unit tests (GPU-free).
#=============================================================================
# Cover behavior that LIT cannot. Plain main() (no GTest), matching the other
# MLIR-side unit tests.

message(STATUS "Configuring MLIR dialect/pass unit tests")

add_executable(test-pool-domain-policy test_pool_domain_policy.cpp)
target_include_directories(test-pool-domain-policy PRIVATE
  ${CMAKE_SOURCE_DIR}/backend-mlir-compiler/custom-op-mlir/src
)
target_link_libraries(test-pool-domain-policy PRIVATE mlir_compilation_proto)
add_test(NAME PoolDomainPolicyUnit COMMAND test-pool-domain-policy)

# Downstream projects can use a legacy .td path as the main mlir-tblgen input.
# A forwarding include alone exits successfully but emits no C++ interface.
set(hip_build_includes "${PROJECT_BINARY_DIR}/include")
set(hip_tablegen_includes "${PROJECT_SOURCE_DIR}/include" "${hip_build_includes}"
  ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
list(REMOVE_DUPLICATES hip_tablegen_includes)
list(TRANSFORM hip_tablegen_includes PREPEND "-I")
foreach(interface IN ITEMS
    "HipDpsOpInterface;HipDpsOp"
    "HipElementMoveInterface;ElementMoveOpInterface"
    "HipOpStateInterface;OpStateOpInterface"
    "RuntimeAccessOpInterface;RuntimeAccessOpInterface")
  list(GET interface 0 td_name)
  list(GET interface 1 cpp_name)
  foreach(output IN ITEMS decls defs)
    set(test_name "HipLegacyTableGen.${td_name}.${output}")
    add_test(NAME ${test_name} COMMAND ${MLIR_TABLEGEN_EXE}
      ${hip_tablegen_includes} -gen-op-interface-${output}
      "${hip_build_includes}/hip/Dialect/IR/${td_name}.td")
    if(output STREQUAL "decls")
      set(expected "class ${cpp_name}[^a-zA-Z0-9_]")
    else()
      set(expected "mlir::hip::${cpp_name}::")
    endif()
    set_tests_properties(${test_name} PROPERTIES PASS_REGULAR_EXPRESSION "${expected}")
  endforeach()
endforeach()

add_executable(test-runtime-lowering-contracts
  test_runtime_lowering_contracts.cpp
)
target_include_directories(test-runtime-lowering-contracts PRIVATE
  ${CMAKE_SOURCE_DIR}/lib/Conversion/HipToLLVM
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)
target_link_libraries(test-runtime-lowering-contracts PRIVATE
  HipToLLVM
  MLIRParser
)
add_test(NAME RuntimeLoweringContractsUnit
  COMMAND test-runtime-lowering-contracts
)

# describeAttention reads every form of hip.multi_head_attention and refuses
# the malformed ones. LIT cannot check the fields of the description, which no
# pass prints.
add_executable(test-attention-desc test_attention_desc.cpp)

target_compile_features(test-attention-desc PRIVATE cxx_std_17)

target_include_directories(test-attention-desc PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

target_link_libraries(test-attention-desc PRIVATE
  HipDialectIR
  MLIRParser
)

add_test(NAME AttentionDescUnit COMMAND test-attention-desc)

set_target_properties(test-attention-desc PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# The profitability rule of the rocMLIR attention kernels is a function of
# the described attention and two target facts. No pass prints its answer for
# a shape, so the table of measured shapes is checked here.
add_executable(test-rocmlir-attention-profit test_rocmlir_attention_profit.cpp)

target_compile_features(test-rocmlir-attention-profit PRIVATE cxx_std_17)

target_include_directories(test-rocmlir-attention-profit PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

target_link_libraries(test-rocmlir-attention-profit PRIVATE
  HipRocMlirTransforms
  HipDialectIR
  MLIRParser
)

add_test(NAME RocMlirAttentionProfitUnit COMMAND test-rocmlir-attention-profit)

set_target_properties(test-rocmlir-attention-profit PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# The implementation_attrs of the attention tosa.custom op are text that two
# libraries read: the codec must round-trip every setting and refuse every
# other text. It needs nothing of MLIR's IR.
add_executable(test-tosa-attention-attrs test_tosa_attention_attrs.cpp)

target_compile_features(test-tosa-attention-attrs PRIVATE cxx_std_17)

target_include_directories(test-tosa-attention-attrs PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${LLVM_INCLUDE_DIRS}
)

target_link_libraries(test-tosa-attention-attrs PRIVATE
  HipToTosa
)

add_test(NAME TosaAttentionAttrsUnit COMMAND test-tosa-attention-attrs)

set_target_properties(test-tosa-attention-attrs PROPERTIES
  FOLDER "mlir/Test/Unit"
)

#=============================================================================
# ONNX-dtype -> MLIR-type mapping unit test (GPU-free).
#=============================================================================
# Covers onnxElementTypeToMlirDenseElementType (morphizen/mlir-imp), which LIT
# cannot reach: hip-mlir-opt has no ONNX front end and only consumes textual
# MLIR. Regression guard for the QDQ UINT16 sign-flip (inline UINT16 dense
# constants must stay ui16, not signless i16). Plain main() (no GTest).

add_executable(test-dtype-mapping test_dtype_mapping.cpp)

target_compile_features(test-dtype-mapping PRIVATE cxx_std_17)

target_include_directories(test-dtype-mapping PRIVATE
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
  ${CMAKE_SOURCE_DIR}/morphizen/mlir-imp/src  # mlir-constants.hpp
)

target_link_libraries(test-dtype-mapping PRIVATE
  mlir-imp
  MLIRIR
  MLIRSupport
)

add_test(NAME MlirDtypeMappingUnit
  COMMAND test-dtype-mapping
)

set_target_properties(test-dtype-mapping PROPERTIES
  FOLDER "mlir/Test/Unit"
)

#=============================================================================
# Loom packed-matmul image checks and launcher test (lib/Loom/Runtime), in
# builds with HIP_EP_ENABLE_LOOM. Structural checks of ahead-of-time images
# (lib/Loom/Runtime/packed_matmul_image.h). GPU-free; plain main().
if(HIP_EP_ENABLE_LOOM)

# On Windows the launcher tests here and in loom/ are compiled by HIP's clang
# (hip_add_executable) and linked by MSVC's linker, so they need
# clang_rt.builtins for the half-precision conversions clang emits.
if(WIN32 AND NOT BUILD_MOCK_RUNTIME AND THEROCK_DIST)
  include("${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/cmake/hip_utils.cmake")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env HIPCC_VERBOSE=0 ${HIPCC_ENV}
            ${HIPCC_EXECUTABLE} -print-libgcc-file-name --rtlib=compiler-rt
    OUTPUT_VARIABLE HIP_LOOM_TEST_CLANG_RT OUTPUT_STRIP_TRAILING_WHITESPACE)
  file(TO_CMAKE_PATH "${HIP_LOOM_TEST_CLANG_RT}" HIP_LOOM_TEST_CLANG_RT)
  if(NOT EXISTS "${HIP_LOOM_TEST_CLANG_RT}")
    message(FATAL_ERROR "Loom launcher tests need clang_rt.builtins, but "
                        "${HIPCC_EXECUTABLE} names '${HIP_LOOM_TEST_CLANG_RT}'")
  endif()
  # TheRock's HIP runtime next to the build's programs, as in the installed
  # package: Windows would otherwise load the display driver's older runtime
  # from System32, which cannot report physical compute units. Every test
  # program that runs Loom depends on this target.
  file(GLOB _loom_hip_runtime_dlls "${THEROCK_DIST}/bin/amdhip64_*.dll"
       "${THEROCK_DIST}/bin/amd_comgr*.dll" "${THEROCK_DIST}/bin/hiprtc*.dll")
  set(_loom_hip_runtime_stamp "${CMAKE_CURRENT_BINARY_DIR}/hip-loom-runtime.stamp")
  add_custom_command(OUTPUT "${_loom_hip_runtime_stamp}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_loom_hip_runtime_dlls}
            "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
    COMMAND ${CMAKE_COMMAND} -E touch "${_loom_hip_runtime_stamp}"
    DEPENDS ${_loom_hip_runtime_dlls}
    COMMENT "Staging TheRock's HIP runtime for the Loom tests"
    VERBATIM)
  add_custom_target(hip-loom-test-runtime DEPENDS "${_loom_hip_runtime_stamp}")
  # Narrow argv and file functions in the test programs take UTF-8 paths.
  set(HIP_LOOM_UTF8_MANIFEST
      "${PROJECT_SOURCE_DIR}/lib/Loom/Toolchain/utf8-code-page.manifest")
endif()

add_executable(test-packed-matmul-image loom/test_packed_matmul_image.cpp)
target_compile_features(test-packed-matmul-image PRIVATE cxx_std_17)
target_include_directories(test-packed-matmul-image PRIVATE
  ${CMAKE_SOURCE_DIR}/lib/Loom/Runtime
  ${CMAKE_BINARY_DIR}/schemas
)
target_link_libraries(test-packed-matmul-image PRIVATE flatbuffers::flatbuffers)
add_dependencies(test-packed-matmul-image HipSchemas)
add_test(NAME PackedMatmulImage COMMAND test-packed-matmul-image)
set_target_properties(test-packed-matmul-image PROPERTIES FOLDER "mlir/Test/Unit")

# On-device check of the packed-matmul launcher (lib/Loom/Runtime/packed_matmul.cpp) with
# a hand-built image of two probe kernels. Real runtime, needs a GPU.
if(NOT BUILD_MOCK_RUNTIME AND THEROCK_DIST)
  find_package(hip CONFIG REQUIRED)
  # The launcher reads the GPU through ROCr on Linux and through HIP on Windows.
  set(_packed_rocr "")
  if(NOT WIN32)
    find_package(hsa-runtime64 CONFIG REQUIRED)
    set(_packed_rocr hsa-runtime64::hsa-runtime64)
  endif()
  # TheRock's clang: under lib/llvm/bin, or bin/ in a flat SDK.
  set(_packed_probe_clang "${THEROCK_DIST}/lib/llvm/bin/clang${CMAKE_EXECUTABLE_SUFFIX}")
  if(NOT EXISTS "${_packed_probe_clang}")
    set(_packed_probe_clang "${THEROCK_DIST}/bin/clang${CMAKE_EXECUTABLE_SUFFIX}")
  endif()
  # One probe code object per processor the Loom toolchain targets
  # (<processor>.hsaco); the test loads the one for the GPU it runs on, not the
  # build machine's.
  get_property(_packed_probe_archs GLOBAL PROPERTY HIP_LOOM_PROCESSORS)
  set(_packed_probe ${CMAKE_CURRENT_BINARY_DIR}/packed_matmul_probe)
  set(_packed_probe_objects "")
  foreach(_arch IN LISTS _packed_probe_archs)
    add_custom_command(
      OUTPUT ${_packed_probe}/${_arch}.hsaco
      COMMAND ${CMAKE_COMMAND} -E make_directory ${_packed_probe}
      COMMAND ${_packed_probe_clang} -x hip
              --offload-arch=${_arch} --cuda-device-only
              --no-gpu-bundle-output -O2 --rocm-path=${THEROCK_DIST}
              -o ${_packed_probe}/${_arch}.hsaco
              ${CMAKE_CURRENT_SOURCE_DIR}/loom/packed_matmul_probe.hip
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/loom/packed_matmul_probe.hip
      COMMENT "Compiling packed-matmul probe kernels for ${_arch}")
    list(APPEND _packed_probe_objects ${_packed_probe}/${_arch}.hsaco)
  endforeach()
  add_custom_target(packed-matmul-probe DEPENDS ${_packed_probe_objects})

  # The project's flatbuffers first: ROCm's include directory (via hip::host)
  # carries an older copy.
  get_target_property(_packed_fb_includes flatbuffers::flatbuffers
                      INTERFACE_INCLUDE_DIRECTORIES)
  set(_packed_launch_includes
    ${CMAKE_SOURCE_DIR}/lib/Loom/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/real
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_BINARY_DIR}/schemas)
  if(WIN32)
    # The launcher uses clang extensions MSVC lacks, so HIP's clang compiles
    # the test (hip_add_executable); include directories go to it as plain
    # paths.
    set(_packed_fb_paths "")
    foreach(_dir IN LISTS _packed_fb_includes)
      if(_dir MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
        list(APPEND _packed_fb_paths "${CMAKE_MATCH_1}")
      elseif(NOT _dir MATCHES "^\\$<")
        list(APPEND _packed_fb_paths "${_dir}")
      endif()
    endforeach()
    hip_add_executable(test-packed-matmul-launch
      loom/test_packed_matmul_launch.cpp
      ${CMAKE_SOURCE_DIR}/lib/Loom/Runtime/packed_matmul.cpp
      INCLUDE_DIRECTORIES ${_packed_fb_paths} ${_packed_launch_includes}
      COMPILE_OPTIONS -std=c++17 -DHIPDNN_EP_REAL_RUNTIME=1
      LINK_LIBRARIES flatbuffers::flatbuffers "${HIP_LOOM_TEST_CLANG_RT}"
      DEPENDS HipSchemas packed-matmul-probe hip-loom-test-runtime)
    # The compile commands read the generated image schema header.
    add_dependencies(test-packed-matmul-launch_hip_compile HipSchemas)
    target_sources(test-packed-matmul-launch PRIVATE "${HIP_LOOM_UTF8_MANIFEST}")
  else()
    add_executable(test-packed-matmul-launch
      loom/test_packed_matmul_launch.cpp
      ${CMAKE_SOURCE_DIR}/lib/Loom/Runtime/packed_matmul.cpp)
    target_compile_features(test-packed-matmul-launch PRIVATE cxx_std_17)
    target_compile_definitions(test-packed-matmul-launch PRIVATE
      HIPDNN_EP_REAL_RUNTIME=1)
    target_include_directories(test-packed-matmul-launch BEFORE PRIVATE
      ${_packed_fb_includes})
    target_include_directories(test-packed-matmul-launch PRIVATE
      ${_packed_launch_includes})
    target_link_libraries(test-packed-matmul-launch PRIVATE
      hip::host ${_packed_rocr} flatbuffers::flatbuffers)
    add_dependencies(test-packed-matmul-launch HipSchemas packed-matmul-probe)
  endif()
  add_test(NAME PackedMatmulLaunch
    COMMAND test-packed-matmul-launch ${_packed_probe})
  set_tests_properties(PackedMatmulLaunch PROPERTIES LABELS "gpu"
    SKIP_RETURN_CODE 77)
  set_target_properties(test-packed-matmul-launch PROPERTIES
    FOLDER "mlir/Test/Unit")
endif()
endif() # HIP_EP_ENABLE_LOOM

# GPU-free numeric reference for fused QDQ LpNormalization (L2 == RMS/sqrt(N)).
add_executable(test-qlpnormalization-ref test_qlpnormalization_ref.cpp)

target_compile_features(test-qlpnormalization-ref PRIVATE cxx_std_17)

target_include_directories(test-qlpnormalization-ref PRIVATE
  ${LLVM_INCLUDE_DIRS}
)

target_link_libraries(test-qlpnormalization-ref PRIVATE
  LLVMSupport
)

add_test(NAME QLpNormalizationRefUnit
  COMMAND test-qlpnormalization-ref
)

set_target_properties(test-qlpnormalization-ref PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# GPU-free tests for the rocMLIR autotune candidate selection. The selection
# file has no HIP or MLIR dependency, so it compiles here directly.
add_executable(test-adaptive-benchmark
  test_adaptive_benchmark.cpp
  ${CMAKE_SOURCE_DIR}/lib/Compiler/RocMlir/AdaptiveBenchmark.cpp
)

target_compile_features(test-adaptive-benchmark PRIVATE cxx_std_17)

target_include_directories(test-adaptive-benchmark PRIVATE
  ${CMAKE_SOURCE_DIR}/include
)

add_test(NAME AdaptiveBenchmarkUnit
  COMMAND test-adaptive-benchmark
)

set_target_properties(test-adaptive-benchmark PROPERTIES
  FOLDER "mlir/Test/Compiler"
)

# The artifact ABI fingerprint: which runtime changes move it, and how the
# custom op compares the recorded fingerprint with its own. Needs only the
# fingerprint core and the LLVM IR parser, no GPU.
add_executable(test-artifact-abi-fingerprint test_artifact_abi_fingerprint.cpp)
target_compile_features(test-artifact-abi-fingerprint PRIVATE cxx_std_17)
llvm_map_components_to_libnames(_abi_fingerprint_test_llvm_libs
  AsmParser
  BitWriter
)
target_link_libraries(test-artifact-abi-fingerprint PRIVATE
  HipAbiFingerprintCore
  ${_abi_fingerprint_test_llvm_libs}
)
add_test(NAME ArtifactAbiFingerprintUnit COMMAND test-artifact-abi-fingerprint)
set_target_properties(test-artifact-abi-fingerprint PROPERTIES
  FOLDER "mlir/Test/Compiler"
)

add_executable(test-hip-device-selection
  test_hip_device_selection.cpp
  ${CMAKE_SOURCE_DIR}/backend-mlir-compiler/custom-op-mlir/src/HipDeviceSelection.cpp
)

target_compile_features(test-hip-device-selection PRIVATE cxx_std_17)

target_include_directories(test-hip-device-selection PRIVATE
  ${CMAKE_SOURCE_DIR}/backend-mlir-compiler/custom-op-mlir/src
)

add_test(NAME HipDeviceSelectionUnit COMMAND test-hip-device-selection)

set_target_properties(test-hip-device-selection PROPERTIES
  FOLDER "mlir/Test/Compiler"
)

# GPU-free check of the compile-time descriptor launch planners in
# lib/Runtime/Kernels/include/hip_descriptor_plan.h.
add_executable(test-descriptor-plan test_descriptor_plan.cpp)
target_compile_features(test-descriptor-plan PRIVATE cxx_std_17)
target_include_directories(test-descriptor-plan PRIVATE
  ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
)
add_test(NAME DescriptorPlanUnit COMMAND test-descriptor-plan)
set_target_properties(test-descriptor-plan PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# GPU-free rocMLIR checks: elementwise pipeline selection, the lowering of
# hip.multi_head_attention to rock.attention, the attention kernel from the
# fusion to its binary or back to the hip op, how the target
# (arch, rock.num_cu, artifact suffixes) is resolved, how the rocmlir /
# rocmlir_autotune provider options combine with their env vars, and the
# Winograd shape rule's picks.
if(ENABLE_ROCMLIRTRITON)
  if(CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
    set(_rocmlir_link_closure "$<LINK_GROUP:RESCAN,${HIPDNN_ROCMLIR_LINK_LIBS}>")
  else()
    set(_rocmlir_link_closure "${HIPDNN_ROCMLIR_LINK_LIBS}")
  endif()

  foreach(_rocmlir_test IN ITEMS
      "test-rocmlir-elementwise-pipeline;test_rocmlir_elementwise_pipeline.cpp;RocMlirElementwisePipelineUnit"
      "test-rocmlir-attention-lowering;test_rocmlir_attention_lowering.cpp;RocMlirAttentionLoweringUnit"
      "test-rocmlir-attention-kernel;test_rocmlir_attention_kernel.cpp;RocMlirAttentionKernelUnit"
      "test-rocmlir-attention-pieces;test_rocmlir_attention_pieces.cpp;RocMlirAttentionPiecesUnit"
      "test-rocmlir-target;test_rocmlir_target.cpp;RocMlirTargetUnit"
      "test-rocmlir-settings;test_rocmlir_settings.cpp;RocMlirSettingsUnit"
      "test-winograd-rule;test_winograd_rule.cpp;WinogradRuleUnit"
      "test-winograd-gate;test_winograd_gate.cpp;WinogradGateUnit"
      "test-rocmlir-problem-key;test_rocmlir_problem_key.cpp;RocMlirProblemKeyUnit"
      "test-rocmlir-channels-last;test_rocmlir_channels_last.cpp;RocMlirChannelsLastUnit")
    list(GET _rocmlir_test 0 _target)
    list(GET _rocmlir_test 1 _source)
    list(GET _rocmlir_test 2 _ctest_name)
    add_executable(${_target} ${_source})
    target_compile_features(${_target} PRIVATE cxx_std_17)
    target_include_directories(${_target} PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${CMAKE_BINARY_DIR}/include
      ${MLIR_INCLUDE_DIRS}
      ${LLVM_INCLUDE_DIRS}
    )
    target_link_libraries(${_target} PRIVATE
      LibHipCompiler
      HipDialectIR
      HipRocMlirTransforms
      HipDialectTransforms
      HipToTosa
      # HipDialectTransforms (Pipelines.cpp) needs pluginPassesForSlot; with GNU ld
      # static archives resolve left to right, so repeat LibHipCompiler here.
      LibHipCompiler
      "${_rocmlir_link_closure}"
      MLIRIR
      MLIRParser
      MLIRPass
      MLIRSupport
      ${llvm_libs}
    )
    add_test(NAME ${_ctest_name} COMMAND ${_target})
    # TritonToHsaco dlopens triton_amd_codegen by bare name (see deps.cmake).
    if(NOT WIN32)
      set_tests_properties(${_ctest_name} PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/lib")
    endif()
    set_target_properties(${_target} PROPERTIES
      FOLDER "mlir/Test/Unit"
    )
  endforeach()
  # Registers the rocMLIR dialects, whose Triton headers need C++20.
  target_compile_features(test-rocmlir-problem-key PRIVATE cxx_std_20)
  target_compile_features(test-rocmlir-channels-last PRIVATE cxx_std_20)

  # GPU-free check of the provider's HIPDNN_EP_ROCMLIR_DUMP_* variables. It
  # runs CompilerDriver::compile several times in one process, because the dump
  # counter is process-wide.
  add_executable(test-rocmlir-provider-dumps test_rocmlir_provider_dumps.cpp)
  target_compile_features(test-rocmlir-provider-dumps PRIVATE cxx_std_17)
  target_include_directories(test-rocmlir-provider-dumps PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_BINARY_DIR}/schemas
    ${MLIR_INCLUDE_DIRS}
    ${LLVM_INCLUDE_DIRS}
  )
  add_dependencies(test-rocmlir-provider-dumps
    HipDialectIncGen
    HipTypesIncGen
    HipOpsIncGen
    HipPassesIncGen
  )
  target_link_libraries(test-rocmlir-provider-dumps PRIVATE
    LibHipCompiler
    LLVMSupport
    HipSupport
  )
  # After LibHipCompiler so the GNU ld rescan group is the last link item.
  hip_link_rocmlir_closure(test-rocmlir-provider-dumps)
  add_test(NAME RocMlirProviderDumpsUnit COMMAND test-rocmlir-provider-dumps)
  # TritonToHsaco dlopens triton_amd_codegen by bare name (see deps.cmake).
  if(NOT WIN32)
    set_tests_properties(RocMlirProviderDumpsUnit PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/lib")
  endif()
  set_target_properties(test-rocmlir-provider-dumps PROPERTIES
    FOLDER "mlir/Test/Unit"
  )
endif()

# Problem-cache lookup. GPU-free: the test builds an RCAL buffer in memory
# and checks exact string hits, nearest tiles, and group mismatches. It also
# loads the same table as the external LUT JSON that
# --enable-problem-cache-rw reads and writes, which is why it links LLVMSupport
# (llvm::json).
add_executable(test-nearest-conv-tune
  test_nearest_conv_tune.cpp
  ${CMAKE_SOURCE_DIR}/tools/problem-cache/nearest_conv_tune.cpp
)

target_compile_features(test-nearest-conv-tune PRIVATE cxx_std_17)

target_include_directories(test-nearest-conv-tune PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/problem-cache
)

target_link_libraries(test-nearest-conv-tune PRIVATE HipSchemasLib LLVMSupport)

add_test(NAME NearestConvTuneUnit COMMAND test-nearest-conv-tune)

set_target_properties(test-nearest-conv-tune PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# The unpacker of the shipped problem-cache tables. GPU-free: every checked-in
# table is gzipped as lib/Compiler does it and must unpack to the same bytes.
set(_gunzip_test_dir ${CMAKE_CURRENT_BINARY_DIR}/problem_cache_gz)
file(MAKE_DIRECTORY ${_gunzip_test_dir})
file(GLOB _gunzip_test_tables CONFIGURE_DEPENDS
  "${CMAKE_SOURCE_DIR}/tools/problem-cache/lut/*.fb")
set(_gunzip_test_args "")
foreach(_fb IN LISTS _gunzip_test_tables)
  # The glob notices new files only; this one repacks a table that changed.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fb})
  get_filename_component(_stem ${_fb} NAME_WE)
  file(ARCHIVE_CREATE OUTPUT ${_gunzip_test_dir}/${_stem}.fb.gz PATHS ${_fb}
    FORMAT raw COMPRESSION GZip COMPRESSION_LEVEL 9)
  list(APPEND _gunzip_test_args ${_fb} ${_gunzip_test_dir}/${_stem}.fb.gz)
endforeach()
add_executable(test-problem-cache-gunzip
  test_problem_cache_gunzip.cpp
  ${CMAKE_SOURCE_DIR}/tools/problem-cache/gunzip.cpp
)
target_compile_features(test-problem-cache-gunzip PRIVATE cxx_std_17)
target_include_directories(test-problem-cache-gunzip PRIVATE
  ${CMAKE_SOURCE_DIR}/tools/problem-cache
)
add_test(NAME ProblemCacheGunzipUnit
  COMMAND test-problem-cache-gunzip ${_gunzip_test_args})
set_target_properties(test-problem-cache-gunzip PROPERTIES
  FOLDER "mlir/Test/Unit"
)

# libhipep_backend (HIPDNN_EP_BUILD_GGML).
if(HIPDNN_EP_BUILD_GGML)
  add_subdirectory(hipep_backend)
endif()

# The public MLIR graph-input API must accept constant-only graphs.
add_executable(test-mlir-graph-inputs test_mlir_graph_inputs.cpp)
target_compile_features(test-mlir-graph-inputs PRIVATE cxx_std_17)
target_include_directories(test-mlir-graph-inputs PRIVATE
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
  ${CMAKE_SOURCE_DIR}/morphizen/mlir-imp/src
)
target_link_libraries(test-mlir-graph-inputs PRIVATE
  mlir-imp morphizen-ort-api-ext MLIRParser MLIRFuncDialect MLIRIR MLIRSupport
)
add_test(NAME MlirGraphInputsUnit COMMAND test-mlir-graph-inputs)

# Loom backend tests (test/unit/loom), only with HIP_EP_ENABLE_LOOM: a build
# without the backend registers none of them.
if(HIP_EP_ENABLE_LOOM)
  add_subdirectory(loom)
endif()
