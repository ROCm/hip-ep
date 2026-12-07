##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# EP deps (HIP_EP_BUILD_ORT_EP): morphizen build setup, ONNX Runtime, protobuf,
# then add_subdirectory(morphizen). protobuf/ORT are resolved before the
# subdirectory so morphizen reuses the same targets. Included from
# cmake/deps.cmake, which has already parsed deps.txt and found hip.

function(morphizen_add_version_info)
  set(options)
  set(oneValueArgs COMPONENT DIR)
  set(multiValueArgs)
  cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})
  # Query git directly instead of testing for a .git directory: a linked
  # worktree has .git as a file, and that test would reject it.
  execute_process(
    COMMAND "git" rev-parse HEAD
    WORKING_DIRECTORY "${ARG_DIR}"
    OUTPUT_VARIABLE TMP_GIT_COMMIT
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND "git" describe --tags --abbrev=1 HEAD
    WORKING_DIRECTORY "${ARG_DIR}"
    OUTPUT_VARIABLE TMP_VERSION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT TMP_GIT_COMMIT)
    set(TMP_GIT_COMMIT "N/A")
  endif()
  if(NOT TMP_VERSION)
    set(TMP_VERSION "N/A")
  endif()
  set(COMP_GIT_COMMIT ${TMP_GIT_COMMIT} PARENT_SCOPE)
  set(COMP_VERSION ${TMP_VERSION} PARENT_SCOPE)
  message(STATUS "FindPackage Version info: ${ARG_COMPONENT}=${TMP_GIT_COMMIT} ${TMP_VERSION}")
endfunction()

## MorphiZen is vendored in-tree as a git subtree under morphizen.
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/morphizen/CMakeLists.txt")
  message(FATAL_ERROR "MorphiZen sources not found under morphizen (expected as an in-tree git subtree).")
endif()
message(STATUS "Using MorphiZen subtree: morphizen")

# Force static linking for glog to avoid runtime library conflicts
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
set(GLOG_BUILD_SHARED OFF CACHE BOOL "Build glog shared library" FORCE)

# MorphiZen EP build settings, forced before add_subdirectory consumes them.
set(morphizen_ENABLE_RYZENAI_BIN_METADATA OFF CACHE BOOL "Disable ryzenai_bin_metadata" FORCE)
if(NOT morphizen_OUTPUT_NAME)
  set(morphizen_OUTPUT_NAME "hipgpu" CACHE STRING "Set output name" FORCE)
endif()
if(NOT MORPHIZEN_EP_REGISTRATION_NAME)
  set(MORPHIZEN_EP_REGISTRATION_NAME "hipgpu" CACHE STRING "EP registration name for ORT" FORCE)
endif()
set(MORPHIZEN_JSON_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/etc/morphizen_config.json")

# ONNX Runtime resolution (find_package first, official release zip fallback).
#
# The EP links onnxruntime::onnxruntime (headers + import lib). We resolve it
# here, BEFORE add_subdirectory(morphizen), so morphizen's
# find_onnxruntime.cmake -- guarded by `if(NOT TARGET onnxruntime::onnxruntime)`
# -- reuses our target instead of running its own find_package.
#
# Tier 1: find_package against CMAKE_PREFIX_PATH (CI installs a source-built
#   ORT, possibly carrying unreleased patches, into its prefix -> hits here).
# Tier 2: download the official microsoft/onnxruntime release zip (public host)
#   and synthesize the IMPORTED target. ORT is NOT built as a subdirectory:
#   its CMake vendors its own protobuf/abseil/flatbuffers/onnx at versions that
#   collide with ours, so a source subbuild is not viable (download only).
find_package(onnxruntime CONFIG QUIET)
if(NOT onnxruntime_FOUND AND NOT TARGET onnxruntime::onnxruntime)
  # deps.txt pins a single onnxruntime row (release base URL + version in the
  # hash column); derive the per-OS release archive name from the host.
  set(ORT_VERSION "${DEP_HASH_onnxruntime}")
  if(WIN32)
    set(_ort_archive "onnxruntime-win-x64-${ORT_VERSION}.zip")
  else()
    set(_ort_archive "onnxruntime-linux-x64-${ORT_VERSION}.tgz")
  endif()
  set(_ort_url "${DEP_URL_onnxruntime}/v${ORT_VERSION}/${_ort_archive}")

  message(STATUS "onnxruntime not found via find_package; fetching ${_ort_url}")
  FetchContent_Declare(onnxruntime URL "${_ort_url}")
  FetchContent_MakeAvailable(onnxruntime)

  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  if(WIN32)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_SOURCE_DIR}/include"
      IMPORTED_IMPLIB "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.lib"
      IMPORTED_LOCATION "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.dll")
  else()
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_SOURCE_DIR}/include"
      IMPORTED_LOCATION "${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so")
  endif()

  # check-ort-version.cmake reads this; the synthesized path must set it
  # explicitly or the version gate degrades to a WARNING.
  set(onnxruntime_VERSION "${ORT_VERSION}")
  message(STATUS "onnxruntime::onnxruntime synthesized from release zip (v${ORT_VERSION})")
endif()

# Version info baked into the EP. Written after ORT resolution because
# onnxruntime_VERSION is only set there.
morphizen_add_version_info(COMPONENT hip-ep DIR "${CMAKE_SOURCE_DIR}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/version.txt"
     "hip-ep;${COMP_GIT_COMMIT};${COMP_VERSION}\n"
     "onnxruntime;;${onnxruntime_VERSION}\n")
set(MORPHIZEN_VERSION_INFO_FILE "${CMAKE_CURRENT_BINARY_DIR}/version.txt")

# protobuf (+ bundled abseil). Name "Protobuf" matches morphizen's
# FetchContent_Declare so the first-populated wins and morphizen reuses it.
# CMAKE_CXX_STANDARD=17 is required (abseil pins its installed options.h ABI
# from a configure-time _MSVC_LANG probe; C++14 default -> CopyToEncodedBuffer
# link error). See windows-build.yml "Build protobuf from source".
find_package(Protobuf CONFIG QUIET)
if(NOT Protobuf_FOUND AND NOT TARGET protobuf::libprotobuf)
  message(STATUS "protobuf not found; building from source (${DEP_HASH_protobuf})")
  set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(protobuf_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
  set(protobuf_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(protobuf_INSTALL ON CACHE BOOL "" FORCE)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
  # SYSTEM marks protobuf's (and bundled abseil's) include dirs as system
  # headers so their C4100/C4127/etc. warnings don't trip morphizen-core's
  # /W4 /WX. Mirrors morphizen's own protobuf FetchContent_Declare.
  FetchContent_Declare(Protobuf
    SYSTEM
    GIT_REPOSITORY ${DEP_URL_protobuf}
    GIT_TAG ${DEP_HASH_protobuf}
    GIT_SHALLOW TRUE
    GIT_SUBMODULES_RECURSE TRUE
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(Protobuf)
  # morphizen/unit-test/.../proto.cmake calls find_package(Protobuf CONFIG
  # REQUIRED). FetchContent exposes protobuf:: targets but does not always
  # populate Protobuf_DIR for a nested CONFIG-mode find.
  if(TARGET protobuf::libprotobuf)
    if(EXISTS "${Protobuf_BINARY_DIR}/protobuf-config.cmake")
      set(Protobuf_DIR "${Protobuf_BINARY_DIR}" CACHE PATH
          "Protobuf package config (FetchContent)" FORCE)
    elseif(EXISTS "${Protobuf_BINARY_DIR}/cmake/protobuf-config.cmake")
      set(Protobuf_DIR "${Protobuf_BINARY_DIR}/cmake" CACHE PATH
          "Protobuf package config (FetchContent)" FORCE)
    endif()
  endif()
endif()

# Add morphizen subdirectory.
#
# GCC -Wconversion on protobuf >=22 *.pb.h accessors is suppressed at the
# root by marking the generated-header BINARY_DIR as SYSTEM in
# morphizen-{core-static,pattern}; the SYSTEM propagation handles all
# transitive consumers, so no parent-side -Werror override is needed.
# onnx-ir-imp still needs a per-target `-Wno-error=conversion` because
# its .pb.h surface comes from external `onnx_proto` whose
# INTERFACE_INCLUDE_DIRECTORIES we don't control (upstream onnx fix is a
# follow-up).
#
# Mock build (BUILD_MOCK_RUNTIME=ON, the project default): the toolchain by
# definition has no ROCm SDK, so find_package(hip REQUIRED) inside morphizen's
# ort-bridge would fail at configure time. Force morphizen's allocator OFF so
# the EP DLL still compiles in mock mode (it just won't register a HIP-backed
# allocator -- which is fine, mock can't run on GPU anyway). Morphizen's own
# configure-time WARNING for ORT_BRIDGE + ALLOCATOR=OFF is the expected,
# advertised-behavior signal here. Real builds keep morphizen's default (ON).
if(BUILD_MOCK_RUNTIME)
  set(morphizen_ENABLE_HIP_GPU_ALLOCATOR OFF CACHE BOOL "disabled in mock builds (no ROCm SDK available)" FORCE)
endif()

add_subdirectory(morphizen)
