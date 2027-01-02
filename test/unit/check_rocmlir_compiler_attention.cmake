##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# cmake -DTOOL=<hip-rocmlir-compiler> -DMODEL=<mlir> -DOUT=<dir> -P <this>
# hip-rocmlir-compiler passes the f32 head limit of the arch to the fusion: of
# the two attentions of the model it takes one and leaves the ops of the other.
file(MAKE_DIRECTORY "${OUT}")
set(dump "${OUT}/attention_head_limit.hip.mlir")
file(REMOVE "${dump}")
set(ENV{ROCK_ARCH} gfx1151)
set(ENV{HIP_ROCMLIR_SKIP_BENCHMARKING} 1)
execute_process(
  COMMAND "${TOOL}" "${MODEL}" -o "${OUT}/attention_head_limit.out"
    --dump-hip "${dump}" --dump-high-level
  RESULT_VARIABLE result ERROR_VARIABLE log OUTPUT_QUIET)
if(NOT result EQUAL 0 OR NOT EXISTS "${dump}")
  message(FATAL_ERROR "hip-rocmlir-compiler failed (${result}):\n${log}")
endif()
file(READ "${dump}" text)
string(REGEX MATCHALL "func\\.func[^@]*@mlir_attention_" kernels "${text}")
list(LENGTH kernels kernel_count)
if(NOT kernel_count EQUAL 1)
  message(FATAL_ERROR "expected one attention kernel, got ${kernel_count}")
endif()
