##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Compile-time guard: qconv_kernel.hip builds for wave64 targets as well as
# wave32 ones. GPU-free: only needs the HIP-capable compiler to compile device
# code. See check_qconv_wave_size.py for details.
find_package(Python3 COMPONENTS Interpreter)

# Resolve a HIP-capable compiler for the guard. CMAKE_HIP_COMPILER is set by
# enable_language(HIP) in the kernels subdirectory but is directory-scoped and
# not visible here, so also consider the cache handles hip_utils.cmake and the
# HIP package leave behind: amdclang++ (_HIP_CLANGXX) and hipcc
# (HIPCC_EXECUTABLE / hip_HIPCC_EXECUTABLE -- the compiler available on Windows
# CI), then a plain PATH lookup. The script drives whichever it is handed
# (amdclang++ or the hipcc wrapper) identically. CMAKE_CXX_COMPILER is the host
# compiler and cannot target amdgcn, so it is deliberately not used.
set(_qconv_wave_hip_cc "")
foreach(_cand IN ITEMS
    "${CMAKE_HIP_COMPILER}" "${_HIP_CLANGXX}"
    "${HIPCC_EXECUTABLE}" "${hip_HIPCC_EXECUTABLE}")
  if(_cand AND NOT _qconv_wave_hip_cc)
    set(_qconv_wave_hip_cc "${_cand}")
  endif()
endforeach()
if(NOT _qconv_wave_hip_cc)
  # find_program keeps a defined variable, even an empty one: drop it first.
  unset(_qconv_wave_hip_cc)
  find_program(_qconv_wave_hip_cc NAMES amdclang++ clang++ hipcc)
endif()

if(Python3_Interpreter_FOUND AND _qconv_wave_hip_cc)
  add_test(
    NAME QconvWaveSize
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_qconv_wave_size.py
  )
  set(_qconv_wave_env "HIP_CLANG=${_qconv_wave_hip_cc}")
  if(HIPCC_ENV)
    list(APPEND _qconv_wave_env "${HIPCC_ENV}")
  endif()
  set_tests_properties(QconvWaveSize PROPERTIES
    ENVIRONMENT "${_qconv_wave_env}"
    LABELS "kernels")
else()
  message(STATUS
    "Skipping QconvWaveSize test "
    "(python3=${Python3_Interpreter_FOUND}, hip_cc=${_qconv_wave_hip_cc})")
endif()
