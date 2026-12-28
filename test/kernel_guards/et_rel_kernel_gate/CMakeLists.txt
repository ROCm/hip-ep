##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Compile-time guard for static-LDS relocatable AMDGPU ELF (ET_REL) kernels and
# their 1-to-1 symbol + argument ABI contract with hip_descriptor_plan.h.
# GPU-free: compiles the shipping .hip kernel TUs to device objects with the
# ROCm HIP compiler configured by lib/Runtime/Kernels and inspects the emitted
# preprocessed device TUs + ELF/MsgPack metadata in pure Python.
find_package(Python3 COMPONENTS Interpreter)

if(BUILD_HIP_KERNELS AND Python3_Interpreter_FOUND AND HIP_EP_KERNEL_GUARD_CLANG)
  set(_et_rel_gate_args
    "--clang" "${HIP_EP_KERNEL_GUARD_CLANG}"
  )
  if(HIP_EP_KERNEL_GUARD_ROCM_PATH)
    list(APPEND _et_rel_gate_args
      "--rocm-path" "${HIP_EP_KERNEL_GUARD_ROCM_PATH}")
  endif()
  if(HIP_EP_KERNEL_GUARD_DEVICE_LIB_DIR)
    list(APPEND _et_rel_gate_args
      "--device-lib-dir" "${HIP_EP_KERNEL_GUARD_DEVICE_LIB_DIR}")
  endif()
  foreach(_inc IN LISTS HIP_EP_KERNEL_GUARD_INCLUDE_DIRS)
    if(_inc)
      list(APPEND _et_rel_gate_args "--include-dir" "${_inc}")
    endif()
  endforeach()

  add_test(
    NAME EtRelKernelGate
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_et_rel_kernels.py
            ${_et_rel_gate_args}
    COMMAND_EXPAND_LISTS
  )
  set_tests_properties(EtRelKernelGate PROPERTIES LABELS "kernels")
else()
  message(STATUS
    "Skipping EtRelKernelGate test "
    "(BUILD_HIP_KERNELS=${BUILD_HIP_KERNELS}, "
    "python3=${Python3_Interpreter_FOUND}, "
    "hip_clang=${HIP_EP_KERNEL_GUARD_CLANG})")
endif()
