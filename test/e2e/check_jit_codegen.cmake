##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

set(ENV{HIPDNN_EP_JIT_CODEGEN_OPT_LEVEL} "${LEVEL}")
execute_process(
    COMMAND "${TOOL}" "${ARTIFACT}" --verbose --validate
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
    TIMEOUT 60
)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "JIT execution failed (${result}):\n${output}\n${error}")
endif()

if(LEVEL STREQUAL "invalid")
    set(expected "HIPDNN_EP_JIT_CODEGEN_OPT_LEVEL must be a single digit 0..3; using default")
else()
    set(expected "LlvmIrJit: HIPDNN_EP_JIT_CODEGEN_OPT_LEVEL=${LEVEL}")
endif()
string(FIND "${output}\n${error}" "${expected}" position)
if(position EQUAL -1)
    message(FATAL_ERROR "Missing JIT setting diagnostic '${expected}':\n${output}\n${error}")
endif()
