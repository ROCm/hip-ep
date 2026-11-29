##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

#=============================================================================
# E2E Integration Tests
#=============================================================================
# These tests compile MLIR → DLL and execute them to verify end-to-end
# functionality. Auto-discovers .mlir files from test/lit/e2e/.

message(STATUS "Configuring E2E integration tests")

# Native .dll/.so artifacts are opt-in (HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS,
# default OFF). When that support is off, compile and execute the LLVM IR
# bitcode path instead.
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
  set(_e2e_mode NATIVE)
  set(_e2e_ext "${CMAKE_SHARED_LIBRARY_SUFFIX}")
else()
  set(_e2e_mode LLVM_IR)
  set(_e2e_ext ".bc")
endif()

# Auto-discover all .mlir test files from test/lit/e2e/
file(GLOB MLIR_E2E_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../lit/e2e/*.mlir")

# For each .mlir file, create compile + execute test pair
foreach(test_file ${MLIR_E2E_TESTS})
    # Extract test name (filename without extension)
    get_filename_component(test_name ${test_file} NAME_WE)

    # Per-test isolated directory prevents constants file collisions under
    # parallel ctest. Each test writes its own constants.bin here.
    set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/${test_name}")
    file(MAKE_DIRECTORY "${test_dir}")

    # Output artifact path (inside per-test dir): the platform's shared library
    # (.dll / .so) when native artifacts are enabled, .bc otherwise.
    set(artifact_output "${test_dir}/${test_name}${_e2e_ext}")

    # Test 1: Compile .mlir → artifact.
    # WORKING_DIRECTORY is set to the per-test dir so constants.bin
    # (the default constants filename) is written there.
    # --mode NATIVE (when enabled) keeps the ELF init/fini check below
    # meaningful and exercises the native loader path.
    add_test(NAME E2E_Compile_${test_name}
        COMMAND $<TARGET_FILE:hip-compiler>
            "${test_file}"
            -o "${artifact_output}"
            --mode ${_e2e_mode}
        WORKING_DIRECTORY "${test_dir}"
    )

    # Test 2: Execute the artifact.
    # WORKING_DIRECTORY matches the compile step so hip-test resolves
    # constants.bin from the same per-test dir via DiskFileSystem(".").
    add_test(NAME E2E_Execute_${test_name}
        COMMAND $<TARGET_FILE:hip-test>
            "${artifact_output}"
            --verbose
            --validate
        WORKING_DIRECTORY "${test_dir}"
    )

    set_tests_properties(E2E_Execute_${test_name} PROPERTIES
        DEPENDS E2E_Compile_${test_name}
    )
endforeach()

list(LENGTH MLIR_E2E_TESTS num_tests)
message(STATUS "Configured ${num_tests} E2E test(s)")

if(NOT HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
    set_tests_properties(E2E_Compile_test_add_model PROPERTIES
        FIXTURES_SETUP jit_codegen_artifact
    )
    foreach(level 0 1 2 3 invalid)
        add_test(NAME E2E_JitCodegen_${level}
            COMMAND ${CMAKE_COMMAND}
                "-DTOOL=$<TARGET_FILE:hip-test>"
                "-DARTIFACT=${CMAKE_CURRENT_BINARY_DIR}/test_add_model/test_add_model.bc"
                "-DLEVEL=${level}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/check_jit_codegen.cmake"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test_add_model"
        )
        set_tests_properties(E2E_JitCodegen_${level} PROPERTIES
            FIXTURES_REQUIRED jit_codegen_artifact
            RUN_SERIAL TRUE
        )
    endforeach()
endif()

#=============================================================================
# hipsr pipeline
#=============================================================================
# Named models compiled with HIPDNN_EP_HIPSR=1. convert-onnx-to-hipsr does not
# cover the rest of the globbed E2E models.
#
# HIPDNN_EP_STRICT=1 makes the compiler abort on a pass failure instead of
# writing an artifact that would fall back to CPU: without it a broken pipeline
# still produces a passing execute step.
set(hipsr_e2e_models test_hipsr_matmul_model)

foreach(test_name ${hipsr_e2e_models})
    set(test_file "${CMAKE_CURRENT_SOURCE_DIR}/../lit/e2e/${test_name}.mlir")
    set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/hipsr_${test_name}")
    file(MAKE_DIRECTORY "${test_dir}")
    set(artifact_output "${test_dir}/${test_name}${_e2e_ext}")

    add_test(NAME E2E_Compile_hipsr_${test_name}
        COMMAND ${CMAKE_COMMAND} -E env
            HIPDNN_EP_HIPSR=1
            HIPDNN_EP_STRICT=1
            $<TARGET_FILE:hip-compiler>
                "${test_file}"
                -o "${artifact_output}"
                --mode ${_e2e_mode}
        WORKING_DIRECTORY "${test_dir}"
    )

    add_test(NAME E2E_Execute_hipsr_${test_name}
        COMMAND $<TARGET_FILE:hip-test>
            "${artifact_output}"
            --verbose
            --validate
        WORKING_DIRECTORY "${test_dir}"
    )

    set_tests_properties(E2E_Execute_hipsr_${test_name} PROPERTIES
        DEPENDS E2E_Compile_hipsr_${test_name}
    )
endforeach()

# Linux-only build-stage regression check for two ELF-init bugs that
# actually shipped during the Linux port:
#   1. DT_INIT_ARRAY missing  -> static ctors silently never run -> SIGFPE
#      on first emplace into a zero-init `static std::unordered_map`.
#   2. DT_FINI_ARRAY missing  -> dlclose can't drain __cxa_finalize ->
#      SIGSEGV at process exit walking stale dtor pointers.
# Plus a no-`.ctors` check: a populated .ctors section means LLVM
# regressed back to UseInitArray=false (bug 1 above).
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS AND NOT WIN32)
    set(_init_fini_check_dll
        "${CMAKE_CURRENT_BINARY_DIR}/test_add_model/test_add_model${CMAKE_SHARED_LIBRARY_SUFFIX}")
    add_test(NAME E2E_DLL_HasInitFiniArrays
        COMMAND ${CMAKE_COMMAND} -E env bash -c
            "readelf -d '${_init_fini_check_dll}' | grep -q '(INIT_ARRAY)' && \
             readelf -d '${_init_fini_check_dll}' | grep -q '(FINI_ARRAY)' && \
             ! readelf -S '${_init_fini_check_dll}' | grep -q '\\.ctors '"
    )
    set_tests_properties(E2E_DLL_HasInitFiniArrays PROPERTIES
        DEPENDS E2E_Compile_test_add_model
    )
endif()
