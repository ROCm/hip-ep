##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
get_filename_component(_q40_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT TARGET hipep_q40::hipep_q40)
  add_library(hipep_q40::hipep_q40 SHARED IMPORTED)
  if(WIN32)
    set_target_properties(hipep_q40::hipep_q40 PROPERTIES
      IMPORTED_LOCATION "${_q40_prefix}/bin/hipep_q40.dll"
      IMPORTED_IMPLIB "${_q40_prefix}/lib/hipep_q40.lib")
  else()
    set_target_properties(hipep_q40::hipep_q40 PROPERTIES
      IMPORTED_LOCATION "${_q40_prefix}/lib/libhipep_q40.so")
  endif()
  set_target_properties(hipep_q40::hipep_q40 PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_q40_prefix}/include")
endif()
set(hipep_q40_FOUND TRUE)
