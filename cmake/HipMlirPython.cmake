##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Prepares the LLVM/MLIR build for the hip_mlir Python package
# (BUILD_HIP_MLIR_PYTHON). Include it before FetchContent_MakeAvailable(
# llvm-project) and call hip_configure_mlir_python_bindings().
#
# This is a macro, not a function, so that the unset() calls below reach the
# including scope, where FindPython keeps its results.

macro(hip_configure_mlir_python_bindings)
  # Declares the MLIR Python sources that python/hip_mlir rebuilds into the
  # hip_mlir package; LLVM also builds its own `mlir` package from them. The
  # caller's hidden visibility is what these bindings need when several
  # extension modules share a process. Stub generation runs the extension during
  # the build, so it is skipped: a missing python3xx.dll on PATH cannot then
  # fail configure.
  set(MLIR_ENABLE_BINDINGS_PYTHON ON CACHE BOOL
    "Build the official MLIR Python bindings" FORCE)
  set(MLIR_PYTHON_STUBGEN_ENABLED OFF CACHE BOOL
    "Generate MLIR Python type stubs" FORCE)

  # nanobind searches FindPython (Python_). The rest of this build searches
  # FindPython3. Those are independent, and a second hit tags the extensions
  # for an interpreter that cannot import them. Pin both to the interpreter
  # already selected for the project and drop a stale FindPython result.
  # nanobind must already be installed for that interpreter
  # (pip install "nanobind>=2.9,<3").
  if(NOT Python3_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
  endif()
  set(Python3_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH
    "Interpreter used for the MLIR Python bindings" FORCE)
  set(Python_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH
    "Interpreter used for the MLIR Python bindings" FORCE)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
      "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '', end='')"
    OUTPUT_VARIABLE _hip_python_ext_suffix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _hip_python_ext_rc)
  if(NOT _hip_python_ext_rc EQUAL 0)
    message(FATAL_ERROR
      "Could not query EXT_SUFFIX from ${Python3_EXECUTABLE}")
  endif()
  file(TO_CMAKE_PATH "${_Python_EXECUTABLE}" _hip_python_found)
  file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" _hip_python_wanted)
  if(NOT _hip_python_found STREQUAL _hip_python_wanted)
    foreach(_py_var IN ITEMS
        _Python_EXECUTABLE
        _Python_EXECUTABLE_DEBUG
        _Python_INCLUDE_DIR
        _Python_LIBRARY_RELEASE
        _Python_LIBRARY_DEBUG
        _Python_RUNTIME_LIBRARY_RELEASE
        _Python_RUNTIME_LIBRARY_DEBUG
        _Python_INTERPRETER_PROPERTIES
        _Python_INTERPRETER_SIGNATURE
        _Python_DEVELOPMENT_MODULE_SIGNATURE
        _Python_Compiler_REASON_FAILURE
        _Python_Development_REASON_FAILURE
        _Python_Interpreter_REASON_FAILURE)
      unset(${_py_var} CACHE)
      unset(${_py_var})
    endforeach()
  endif()

  # nanobind caches NB_SUFFIX on first discovery and will not refresh it when
  # the interpreter changes.
  if(DEFINED NB_SUFFIX AND NOT NB_SUFFIX STREQUAL _hip_python_ext_suffix)
    unset(NB_SUFFIX CACHE)
    unset(NB_SUFFIX)
    unset(NB_SUFFIX_S CACHE)
    unset(NB_SUFFIX_S)
  endif()
endmacro()
