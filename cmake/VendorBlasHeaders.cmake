##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

include_guard(GLOBAL)

# Keep successful downloads immutable across reconfigures. Validate cached
# bytes too: an interrupted or edited header must not silently enter runtime.bc.
function(hip_ep_fetch_vendor_blas_header url expected_sha destination)
  if(EXISTS "${destination}")
    file(SHA256 "${destination}" _cached_sha)
    if(_cached_sha STREQUAL expected_sha)
      return()
    endif()
  endif()
  if(NOT HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS)
    message(FATAL_ERROR
      "Missing or mismatched vendor BLAS header: ${destination}. "
      "Provide HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR with complete official headers, "
      "or enable HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS.")
  endif()
  get_filename_component(_directory "${destination}" DIRECTORY)
  file(MAKE_DIRECTORY "${_directory}")
  file(DOWNLOAD "${url}" "${destination}.download"
    STATUS _download_status TIMEOUT 60 INACTIVITY_TIMEOUT 20 TLS_VERIFY ON)
  list(GET _download_status 0 _download_code)
  if(NOT _download_code EQUAL 0)
    message(FATAL_ERROR "Vendor BLAS header download failed: ${url}: ${_download_status}")
  endif()
  file(SHA256 "${destination}.download" _download_sha)
  if(NOT _download_sha STREQUAL expected_sha)
    message(FATAL_ERROR "Vendor BLAS header SHA256 mismatch: ${url}")
  endif()
  file(RENAME "${destination}.download" "${destination}")
endfunction()

# Resolve only declarations for the existing vendor-symbol shim. Never find,
# build, install, or link a BLAS library here; a normal vendor-enabled build
# continues to use find_package(hipblaslt) and its own SDK unchanged.
function(hip_ep_resolve_vendor_blas_headers out_includes out_dependencies)
  set(${out_includes} "" PARENT_SCOPE)
  set(${out_dependencies} "" PARENT_SCOPE)
  if(BUILD_MOCK_RUNTIME OR NOT HIPDNN_EP_DISABLE_VENDOR_BLAS)
    return()
  endif()

  set(HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR "${HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR}" CACHE PATH
    "Complete official hipBLASLt/hipBLAS-common include root for vendor-off builds")
  option(HIPDNN_EP_FETCH_VENDOR_BLAS_HEADERS
    "Fetch pinned API headers when a vendor-off build uses a HIP-only SDK" ON)

  if(HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR)
    set(_include "${HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR}")
  else()
    set(_include "${THEROCK_DIST}/include")
  endif()
  set(_missing "")
  foreach(_header IN ITEMS
      hipblaslt/hipblaslt.h hipblaslt/hipblaslt-ext.hpp
      hipblaslt/hipblaslt-types.h hipblaslt/hipblaslt_float8.h
      hipblaslt/hipblaslt-export.h hipblaslt/hipblaslt-version.h
      hipblas-common/hipblas-common.h)
    if(NOT EXISTS "${_include}/${_header}")
      list(APPEND _missing "${_header}")
    endif()
  endforeach()

  if(_missing AND HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR)
    message(FATAL_ERROR
      "HIPDNN_EP_VENDOR_BLAS_INCLUDE_DIR is incomplete: ${_include}; missing ${_missing}")
  endif()
  if(_missing)
    set(_root "${CMAKE_BINARY_DIR}/_deps/hipblaslt-headers")
    set(_include "${_root}/include")
    set(_manifest "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/vendor_blas_headers.txt")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_manifest}")
    file(STRINGS "${_manifest}" _entries)
    foreach(_entry IN LISTS _entries)
      if(_entry MATCHES "^#" OR _entry STREQUAL "")
        continue()
      endif()
      list(GET _entry 0 _dependency)
      list(GET _entry 1 _upstream_path)
      list(GET _entry 2 _local_path)
      list(GET _entry 3 _sha)
      if(NOT DEP_URL_${_dependency} OR NOT DEP_HASH_${_dependency})
        message(FATAL_ERROR "Missing ${_dependency} version from cmake/deps.txt")
      endif()
      hip_ep_fetch_vendor_blas_header(
        "${DEP_URL_${_dependency}}/${DEP_HASH_${_dependency}}/${_upstream_path}"
        "${_sha}" "${_root}/${_local_path}")
    endforeach()

    # Version 1.1.0 is the public header API at the pinned ROCm 7.1.0 commit.
    # No matching vendor binary is built or loaded in this mode.
    set(hipblaslt_VERSION_MAJOR 1)
    set(hipblaslt_VERSION_MINOR 1)
    set(hipblaslt_VERSION_PATCH 0)
    set(hipblaslt_VERSION_TWEAK 0)
    configure_file("${_root}/hipblaslt-version.h.in"
      "${_include}/hipblaslt/hipblaslt-version.h" @ONLY)
    configure_file(
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/vendor_blas_headers/hipblaslt-export.h"
      "${_include}/hipblaslt/hipblaslt-export.h" COPYONLY)
    message(STATUS "Using pinned hipBLASLt API headers only (no BLAS library): ${_include}")
  else()
    message(STATUS "Using SDK hipBLASLt API headers only (no BLAS library): ${_include}")
  endif()

  file(GLOB_RECURSE _headers CONFIGURE_DEPENDS
    "${_include}/hipblaslt/*.h" "${_include}/hipblaslt/*.hpp"
    "${_include}/hipblas-common/*.h")
  set(${out_includes} "${_include}" PARENT_SCOPE)
  set(${out_dependencies} "${_headers}" PARENT_SCOPE)
endfunction()
