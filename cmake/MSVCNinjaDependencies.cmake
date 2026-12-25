##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
include_guard(GLOBAL)

# CMake can misdecode a localized /showIncludes prefix on Windows, causing
# Ninja to miss header dependencies silently. VSLANG is only a preference:
# installations without English compiler resources still emit localized text.
# Probe the actual output without transcoding so Ninja receives the exact bytes
# emitted by cl.exe, including in a build tree with a previously cached prefix.
function(hipdnn_msvc_probe_includes language)
  set(_probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/HipepMsvcIncludes/${language}")
  file(MAKE_DIRECTORY "${_probe_dir}")
  file(WRITE "${_probe_dir}/hipdnn_prefix_probe.h" "\n")
  file(WRITE "${_probe_dir}/main.c"
       "#include \"hipdnn_prefix_probe.h\"\nint hipdnn_prefix_probe(void) { return 0; }\n")
  execute_process(
    COMMAND "${CMAKE_${language}_COMPILER}"
            ${CMAKE_${language}_COMPILER_ID_ARG1}
            /nologo /showIncludes /c main.c
    WORKING_DIRECTORY "${_probe_dir}"
    RESULT_VARIABLE _probe_result
    OUTPUT_VARIABLE _probe_output
    ERROR_VARIABLE _probe_error
    ENCODING NONE
    TIMEOUT 30)
  string(REPLACE "\r\n" "\n" _probe_output "${_probe_output}\n${_probe_error}")
  if(NOT _probe_result EQUAL 0 OR NOT _probe_output MATCHES
      "(^|\n)([^\n]*:[ \t]+)([A-Za-z]:[\\\\/]|/)[^\n]*hipdnn_prefix_probe\\.h")
    message(FATAL_ERROR
      "Cannot determine the actual MSVC ${language} /showIncludes prefix. "
      "Refusing to generate Ninja rules with missing header dependencies. "
      "Compiler result: ${_probe_result}\n${_probe_output}")
  endif()
  set(CMAKE_${language}_CL_SHOWINCLUDES_PREFIX "${CMAKE_MATCH_2}" PARENT_SCOPE)
  set(CMAKE_CL_SHOWINCLUDES_PREFIX "${CMAKE_MATCH_2}" PARENT_SCOPE)
endfunction()

if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
  set(ENV{VSLANG} "1033")
  hipdnn_msvc_probe_includes(C)
  hipdnn_msvc_probe_includes(CXX)
endif()

macro(hipdnn_msvc_ninja_host_launcher)
  if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    # Install after the pinned LLVM/protobuf dependency targets are defined.
    # This also changes project compile commands once, repairing host objects
    # produced with missing header dependencies without invalidating LLVM.
    # Preserve an existing launcher such as sccache behind the environment shim.
    foreach(_hip_msvc_lang C CXX)
      list(FIND CMAKE_${_hip_msvc_lang}_COMPILER_LAUNCHER
           "VSLANG=1033" _hip_msvc_language_index)
      if(_hip_msvc_language_index EQUAL -1)
        set(_hip_msvc_old_launcher "${CMAKE_${_hip_msvc_lang}_COMPILER_LAUNCHER}")
        set(CMAKE_${_hip_msvc_lang}_COMPILER_LAUNCHER
            "${CMAKE_COMMAND}" -E env "VSLANG=1033" --)
        if(_hip_msvc_old_launcher)
          list(APPEND CMAKE_${_hip_msvc_lang}_COMPILER_LAUNCHER ${_hip_msvc_old_launcher})
        endif()
      endif()
    endforeach()
  endif()
endmacro()
