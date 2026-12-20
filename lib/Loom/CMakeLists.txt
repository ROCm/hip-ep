##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# The Loom compiler backend (HIP_EP_ENABLE_LOOM). Everything Loom-specific
# lives under this directory; the HIP pipeline reaches it only through
# include/hip/Loom/Loom.h.

set(HIP_EP_LOOM_TOOLCHAIN "" CACHE PATH
    "Prefix produced by lib/Loom/Toolchain/build_toolchain.py")
if(NOT HIP_EP_LOOM_TOOLCHAIN)
  message(FATAL_ERROR "HIP_EP_ENABLE_LOOM requires HIP_EP_LOOM_TOOLCHAIN")
endif()

# The third_party/hrx-system gitlink is the pin. The submodule must be checked
# out at that commit, and the toolchain must have been built from that
# checkout: its manifest records the revision and tree build_toolchain.py built.
set(_loom_source "${PROJECT_SOURCE_DIR}/third_party/hrx-system")
set(_loom_manifest_file "${HIP_EP_LOOM_TOOLCHAIN}/toolchain.json")
find_package(Git REQUIRED)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${PROJECT_SOURCE_DIR}"
          ls-files --stage -- third_party/hrx-system
  OUTPUT_VARIABLE _loom_gitlink OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _loom_git_result)
if(NOT _loom_git_result EQUAL 0 OR
   NOT _loom_gitlink MATCHES "^160000 ([0-9a-f]+) ")
  message(FATAL_ERROR "No third_party/hrx-system gitlink in ${PROJECT_SOURCE_DIR}")
endif()
set(_loom_pinned "${CMAKE_MATCH_1}")
# Without its own .git, git -C would read the hip-ep checkout instead.
if(NOT EXISTS "${_loom_source}/.git")
  message(FATAL_ERROR
    "third_party/hrx-system is not a git checkout. Run:\n"
    "  git submodule update --init --depth 1 third_party/hrx-system")
endif()
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${_loom_source}" rev-parse HEAD "HEAD^{tree}"
          --git-path HEAD
  OUTPUT_VARIABLE _loom_checkout OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _loom_git_result)
string(REPLACE "\n" ";" _loom_checkout "${_loom_checkout}")
list(LENGTH _loom_checkout _loom_checkout_length)
if(NOT _loom_git_result EQUAL 0 OR NOT _loom_checkout_length EQUAL 3)
  message(FATAL_ERROR "Cannot read the third_party/hrx-system checkout")
endif()
list(GET _loom_checkout 0 _loom_revision)
list(GET _loom_checkout 1 _loom_tree)
list(GET _loom_checkout 2 _loom_head_file)
if(NOT IS_ABSOLUTE "${_loom_head_file}")
  set(_loom_head_file "${_loom_source}/${_loom_head_file}")
endif()
if(NOT _loom_revision STREQUAL _loom_pinned)
  message(FATAL_ERROR
    "third_party/hrx-system is at ${_loom_revision}, but its gitlink pins "
    "${_loom_pinned}. Run:\n  git submodule update --depth 1 third_party/hrx-system")
endif()
# Moving the checkout rewrites its HEAD file; rebuilding the toolchain rewrites
# the manifest.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_loom_head_file}" "${_loom_manifest_file}")
file(READ "${_loom_manifest_file}" _loom_manifest)
string(JSON _loom_built_revision GET "${_loom_manifest}" source)
string(JSON _loom_built_tree GET "${_loom_manifest}" tree)
if(NOT _loom_built_revision STREQUAL _loom_revision OR
   NOT _loom_built_tree STREQUAL _loom_tree)
  message(FATAL_ERROR
    "The Loom toolchain in ${HIP_EP_LOOM_TOOLCHAIN} was built from "
    "${_loom_built_revision} (tree ${_loom_built_tree}), not the pinned "
    "third_party/hrx-system ${_loom_revision} (tree ${_loom_tree}); rebuild it "
    "with lib/Loom/Toolchain/build_toolchain.py")
endif()

# hip-loom-prepare is built inside the toolchain from Tools/prepare: the
# toolchain must have been built from the sources in this tree
# (build_toolchain.py's prepare_sources_sha256).
file(GLOB_RECURSE _loom_prepare_sources CONFIGURE_DEPENDS
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/Tools/prepare"
  "${CMAKE_CURRENT_SOURCE_DIR}/Tools/prepare/*")
list(SORT _loom_prepare_sources)
set(_loom_prepare_identity "")
foreach(_path IN LISTS _loom_prepare_sources)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/Tools/prepare/${_path}" _hash)
  string(APPEND _loom_prepare_identity "${_path}:${_hash}\n")
endforeach()
string(SHA256 _loom_prepare_expected "${_loom_prepare_identity}")
string(JSON _loom_prepare_actual ERROR_VARIABLE _loom_prepare_error
       GET "${_loom_manifest}" prepare_sources)
if(_loom_prepare_error OR NOT _loom_prepare_actual STREQUAL _loom_prepare_expected)
  message(FATAL_ERROR
    "The Loom toolchain's hip-loom-prepare was not built from "
    "lib/Loom/Tools/prepare in this tree; rebuild the toolchain with "
    "build_toolchain.py")
endif()

# Everything model compilation reads from the package directory; its hashes
# form the package identity.
set(HIP_LOOM_PACKAGE_DIR "${CMAKE_BINARY_DIR}/share/hip-ep/loom")
set(HIP_LOOM_TOOLS loom-link loom-compile hip-loom-prepare)
set(_loom_inputs "")
configure_file("${_loom_manifest_file}" "${HIP_LOOM_PACKAGE_DIR}/toolchain.json"
               COPYONLY)
list(APPEND _loom_inputs toolchain.json)
foreach(_tool IN LISTS HIP_LOOM_TOOLS)
  set(_path "bin/${_tool}${CMAKE_EXECUTABLE_SUFFIX}")
  configure_file("${HIP_EP_LOOM_TOOLCHAIN}/${_path}"
                 "${HIP_LOOM_PACKAGE_DIR}/${_path}" COPYONLY)
  string(JSON _expected GET "${_loom_manifest}" sha256 ${_tool})
  file(SHA256 "${HIP_LOOM_PACKAGE_DIR}/${_path}" _actual)
  if(NOT _expected STREQUAL _actual)
    message(FATAL_ERROR "Loom tool ${_tool} does not match toolchain.json")
  endif()
  list(APPEND _loom_inputs "${_path}")
endforeach()

# Kernel recipes and their data, read by model compilation. Each layer keeps
# its recipes under <layer>/Recipes: formats (decoders, codebooks), targets
# (processor resources) and operators (Ops/<Name>). They share one package
# tree, recipes/, so their relative paths must not collide.
set(_loom_recipe_roots Formats/Recipes Targets/Recipes Ops/MatmulPacked/Recipes)
foreach(_root IN LISTS _loom_recipe_roots)
  file(GLOB_RECURSE _loom_recipes CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/${_root}" ${_root}/*)
  foreach(_path IN LISTS _loom_recipes)
    if("recipes/${_path}" IN_LIST _loom_inputs)
      message(FATAL_ERROR "Loom recipe recipes/${_path} is in two layers")
    endif()
    configure_file("${_root}/${_path}" "${HIP_LOOM_PACKAGE_DIR}/recipes/${_path}" COPYONLY)
    list(APPEND _loom_inputs "recipes/${_path}")
  endforeach()
endforeach()

# Schedule tables: one per processor the toolchain generates code for, schema 4
# (Schedules/schedule_table.py). A processor without a table in
# HIP_EP_LOOM_SCHEDULE_DIR gets an empty one, so every projection keeps the
# recipes' built-in schedule. Each table becomes one preference library per
# output storage, linked for every encoding; model compilation sees only those
# libraries.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(HIP_EP_LOOM_SCHEDULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Ops/MatmulPacked/Tuning" CACHE PATH
    "Directory with one packed-matmul schedule table per processor")
set(_loom_generator "${CMAKE_CURRENT_SOURCE_DIR}/Schedules")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_loom_generator}/schedule_library.py"
  "${_loom_generator}/schedule_table.py"
  "${_loom_generator}/schedule_encodings.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/Formats/Formats.def")
string(JSON _loom_target_count ERROR_VARIABLE _loom_targets_error
       LENGTH "${_loom_manifest}" targets)
if(_loom_targets_error OR _loom_target_count EQUAL 0)
  message(FATAL_ERROR
    "${_loom_manifest_file} names no targets; rebuild it with build_toolchain.py")
endif()
math(EXPR _loom_last_target "${_loom_target_count} - 1")
set(HIP_LOOM_PROCESSORS "")
foreach(_index RANGE ${_loom_last_target})
  string(JSON _processor GET "${_loom_manifest}" targets ${_index})
  list(APPEND HIP_LOOM_PROCESSORS "${_processor}")
endforeach()
# Tests that run Loom code objects on the GPU build them for these processors.
set_property(GLOBAL PROPERTY HIP_LOOM_PROCESSORS "${HIP_LOOM_PROCESSORS}")
foreach(_processor IN LISTS HIP_LOOM_PROCESSORS)
  # Hand-written preferences: Ops/MatmulPacked/Tuning/<processor>.rules.loom when present,
  # otherwise the neutral defaults. The packed compiler links
  # recipes/targets/<processor>_rules.loom for every projection.
  set(_rules "recipes/targets/${_processor}_rules.loom")
  set(_source_rules "${HIP_EP_LOOM_SCHEDULE_DIR}/${_processor}.rules.loom")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_source_rules}")
  if(NOT EXISTS "${_source_rules}")
    set(_source_rules
      "${CMAKE_CURRENT_SOURCE_DIR}/Ops/MatmulPacked/Recipes/matmul/schedules/packed_preferences.loom")
  endif()
  configure_file("${_source_rules}" "${HIP_LOOM_PACKAGE_DIR}/${_rules}" COPYONLY)
  list(APPEND _loom_inputs "${_rules}")

  set(_table "recipes/targets/${_processor}.lut.json")
  set(_source_table "${HIP_EP_LOOM_SCHEDULE_DIR}/${_processor}.lut.json")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_source_table}")
  if(EXISTS "${_source_table}")
    configure_file("${_source_table}" "${HIP_LOOM_PACKAGE_DIR}/${_table}"
                   COPYONLY)
  else()
    message(STATUS "Loom: no schedule table for ${_processor}; using an empty one")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -B "${_loom_generator}/schedule_table.py"
              --empty --processor "${_processor}"
              --output "${HIP_LOOM_PACKAGE_DIR}/${_table}"
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
  # One format-blind preference library per output storage
  # (<processor>_<f16|f32>.loom), the same for every encoding.
  file(GLOB _stale "${HIP_LOOM_PACKAGE_DIR}/recipes/targets/${_processor}_f16*.loom"
                   "${HIP_LOOM_PACKAGE_DIR}/recipes/targets/${_processor}_f32*.loom")
  if(_stale)
    file(REMOVE ${_stale})
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B "${_loom_generator}/schedule_library.py"
            "${HIP_LOOM_PACKAGE_DIR}/${_table}" --processor "${_processor}"
            --output-dir "${HIP_LOOM_PACKAGE_DIR}/recipes/targets"
    COMMAND_ERROR_IS_FATAL ANY)
  file(GLOB _libraries RELATIVE "${HIP_LOOM_PACKAGE_DIR}"
       "${HIP_LOOM_PACKAGE_DIR}/recipes/targets/${_processor}_f16.loom"
       "${HIP_LOOM_PACKAGE_DIR}/recipes/targets/${_processor}_f32.loom")
  list(APPEND _loom_inputs "${_table}" ${_libraries})
endforeach()

list(SORT _loom_inputs)
set(_loom_identity "")
set(packed_files "")
foreach(_path IN LISTS _loom_inputs)
  file(SHA256 "${HIP_LOOM_PACKAGE_DIR}/${_path}" _hash)
  string(APPEND _loom_identity "${_path}:${_hash}\n")
  string(APPEND packed_files "  {\"${_path}\", \"${_hash}\"},\n")
  get_filename_component(_dir "${_path}" DIRECTORY)
  if(_dir STREQUAL "bin")
    install(PROGRAMS "${HIP_LOOM_PACKAGE_DIR}/${_path}"
            DESTINATION share/hip-ep/loom/bin)
  else()
    install(FILES "${HIP_LOOM_PACKAGE_DIR}/${_path}"
            DESTINATION "share/hip-ep/loom/${_dir}")
  endif()
endforeach()
# The compiler's own sources also shape its output.
set(_loom_sources Ops/MatmulPacked/Compiler/Loom.cpp
    Ops/MatmulPacked/Compiler/PackedCompiler.cpp Ops/MatmulPacked/Compiler/PackedCompiler.h
    Ops/MatmulPacked/Compiler/PreparedProjection.cpp Ops/MatmulPacked/Compiler/PreparedProjection.h
    Ops/MatmulPacked/Compiler/PackedSchedules.cpp Ops/MatmulPacked/Compiler/PackedSchedules.h
    Formats/Formats.def Core/HostLaunchLowering.cpp Core/HostLaunchLowering.h
    Core/ScheduleForwarding.cpp Core/ScheduleForwarding.h
    Runtime/packed_matmul_image.fbs)
foreach(_path IN LISTS _loom_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/${_path}")
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${_path}" _hash)
  string(APPEND _loom_identity "${_path}:${_hash}\n")
endforeach()
string(SHA256 HIP_LOOM_PACKAGE_ID "${_loom_identity}")
set(packed_processors "")
foreach(_processor IN LISTS HIP_LOOM_PROCESSORS)
  string(APPEND packed_processors "  \"${_processor}\",\n")
endforeach()
configure_file(Core/PackedToolchain.h.in PackedToolchain.h @ONLY)

# The compile pass (include/hip/Loom/Passes.td).
set(LLVM_TARGET_DEFINITIONS ${PROJECT_SOURCE_DIR}/include/hip/Loom/Passes.td)
mlir_tablegen(LoomPasses.h.inc -gen-pass-decls -name Loom)
add_public_tablegen_target(HipLoomPassesIncGen)

add_library(HipLoom STATIC
  Core/DeviceTarget.cpp
  Core/HostLaunchLowering.cpp
  Core/ScheduleForwarding.cpp
  Ops/MatmulPacked/Compiler/Loom.cpp
  Ops/MatmulPacked/Compiler/PackedCompiler.cpp
  Ops/MatmulPacked/Compiler/PackedSchedules.cpp
  Ops/MatmulPacked/Compiler/PreparedProjection.cpp
  Ops/MatmulPacked/Conversion/PackedMatmulLowering.cpp)
target_include_directories(HipLoom
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/Core
          ${CMAKE_CURRENT_SOURCE_DIR}/Formats ${CMAKE_CURRENT_SOURCE_DIR}/Ops/MatmulPacked/Compiler
          # The lowering uses HIP-to-LLVM's memref and op-state helpers.
          ${PROJECT_SOURCE_DIR}/lib/Conversion/HipToLLVM)
add_dependencies(HipLoom HipLoomPassesIncGen)
target_link_libraries(HipLoom
  PUBLIC MLIRPass MLIRIR
  PRIVATE HipDialectIR HipToLLVM MLIRFuncDialect MLIRLLVMDialect HipSchemasLib
          LLVMBinaryFormat LLVMObject LLVMSupport ${CMAKE_DL_LIBS})

# Core/DeviceTarget.cpp loads HIP and ROCr by soname at call time; it uses only
# their headers here. Without them, the backend accepts no encoding.
function(_loom_runtime_soname target out)
  set(_name "")
  if(TARGET ${target})
    get_target_property(_configs ${target} IMPORTED_CONFIGURATIONS)
    foreach(_suffix IN LISTS _configs ITEMS "")
      if(_suffix)
        set(_suffix "_${_suffix}")
      endif()
      foreach(_property IMPORTED_SONAME IMPORTED_LOCATION)
        get_target_property(_value ${target} ${_property}${_suffix})
        if(_value)
          get_filename_component(_name "${_value}" NAME)
          break()
        endif()
      endforeach()
      if(_name)
        break()
      endif()
    endforeach()
  endif()
  set(${out} "${_name}" PARENT_SCOPE)
endfunction()

if(NOT WIN32)
  find_package(hip CONFIG QUIET)
  find_package(hsa-runtime64 CONFIG QUIET)
  _loom_runtime_soname(hip::amdhip64 _loom_hip_runtime)
  _loom_runtime_soname(hsa-runtime64::hsa-runtime64 _loom_hsa_runtime)
  if(_loom_hip_runtime AND _loom_hsa_runtime)
    target_compile_definitions(HipLoom PRIVATE
      "HIP_LOOM_HIP_RUNTIME_LIB=\"${_loom_hip_runtime}\""
      "HIP_LOOM_HSA_RUNTIME_LIB=\"${_loom_hsa_runtime}\"")
    # Only this source: the ROCr include directory can also hold another
    # flatbuffers version than the one the image schema is generated with.
    set_property(SOURCE Core/DeviceTarget.cpp APPEND PROPERTY INCLUDE_DIRECTORIES
      $<TARGET_PROPERTY:hsa-runtime64::hsa-runtime64,INTERFACE_INCLUDE_DIRECTORIES>)
  else()
    # Without them the backend cannot query the GPU it compiles for and
    # would accept no encoding, so a Loom build without them is refused.
    message(FATAL_ERROR "HIP_EP_ENABLE_LOOM requires the HIP and ROCr "
                        "(hsa-runtime64) CMake packages")
  endif()
endif()
