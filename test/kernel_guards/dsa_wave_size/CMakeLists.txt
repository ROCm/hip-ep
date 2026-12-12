##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Compile-time guard: dynamic_sparse_attention_kernel.hip builds for wave64
# targets as well as wave32 ones. GPU-free: only needs the HIP-capable
# compiler to generate device code. See check_dsa_wave_size.py for details.
find_package(Python3 COMPONENTS Interpreter)

# Resolve a HIP-capable compiler for the guard. CMAKE_HIP_COMPILER is set by
# enable_language(HIP) in the kernels subdirectory but is directory-scoped and
# not visible here, so also consider the cache handles hip_utils.cmake and the
# HIP package leave behind: amdclang++ (_HIP_CLANGXX) and hipcc
# (HIPCC_EXECUTABLE / hip_HIPCC_EXECUTABLE -- the compiler available on Windows
# CI), then a plain PATH lookup. The script drives whichever it is handed
# (amdclang++ or the hipcc wrapper) identically. CMAKE_CXX_COMPILER is the host
# compiler and cannot target amdgcn, so it is deliberately not used.
set(_dsa_wave_hip_cc "")
foreach(_cand IN ITEMS
    "${CMAKE_HIP_COMPILER}" "${_HIP_CLANGXX}"
    "${HIPCC_EXECUTABLE}" "${hip_HIPCC_EXECUTABLE}")
  if(_cand AND NOT _dsa_wave_hip_cc)
    set(_dsa_wave_hip_cc "${_cand}")
  endif()
endforeach()
if(NOT _dsa_wave_hip_cc)
  # find_program keeps a defined variable, even an empty one: drop it first.
  unset(_dsa_wave_hip_cc)
  find_program(_dsa_wave_hip_cc NAMES amdclang++ clang++ hipcc)
endif()

if(Python3_Interpreter_FOUND AND _dsa_wave_hip_cc)
  add_test(
    NAME DsaWaveSize
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_dsa_wave_size.py
  )
  set(_dsa_wave_env "HIP_CLANG=${_dsa_wave_hip_cc}")
  if(HIPCC_ENV)
    list(APPEND _dsa_wave_env "${HIPCC_ENV}")
  endif()
  set_tests_properties(DsaWaveSize PROPERTIES
    ENVIRONMENT "${_dsa_wave_env}"
    LABELS "kernels")
else()
  message(STATUS
    "Skipping DsaWaveSize test "
    "(python3=${Python3_Interpreter_FOUND}, hip_cc=${_dsa_wave_hip_cc})")
endif()
