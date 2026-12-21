##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Packed-matmul schedules, included from lib/Loom/CMakeLists.txt once
# HIP_LOOM_PROCESSORS is known. For each processor the package gets, under
# recipes/matmul/schedules/targets/:
#   <processor>.lut.json        the schedule table, schema 4
#                               (generator/schedule_table.py);
#   <processor>_<f16|f32>.loom  one format-blind preference library per output
#                               storage, generated from the table
#                               (generator/schedule_library.py) and the same
#                               for every encoding;
#   <processor>_rules.loom      the target's hand-written preferences.
# The packed compiler links these for every projection (PackedCompiler.cpp);
# model compilation sees only them, never the sources they come from.

set(_matmul_schedules "${CMAKE_CURRENT_LIST_DIR}")
get_filename_component(_matmul_operator "${_matmul_schedules}" DIRECTORY)
set(_matmul_schedule_generator "${_matmul_schedules}/generator")
set(_matmul_schedule_package "recipes/matmul/schedules/targets")
# Loom.FormatBlindRecipes requires shipped tables in every registered folder.
set_property(GLOBAL APPEND PROPERTY HIP_LOOM_SCHEDULE_FOLDERS "${_matmul_schedules}")

# HIP_EP_LOOM_SCHEDULE_DIR holds <processor>.lut.json and, optionally,
# <processor>.rules.loom: this directory by default, a directory of forced
# tables during a tuning sweep (sweep/builds.py). A processor without a table
# there gets an empty one, so every projection keeps the recipes' built-in
# schedule; a directory that does not exist is an error, since it would
# silently drop every table. Build trees configured before the schedules moved
# here cached the old default, Ops/MatmulPacked/Tuning; it now means this
# directory. The name predates other operators' schedules: an operator added
# later takes its own HIP_EP_LOOM_<OPERATOR>_SCHEDULE_DIR, and this variable
# keeps meaning packed matmul's, so existing build trees and sweeps still work.
set(_matmul_schedule_doc
    "Directory with the packed-matmul schedule table and rules of each processor")
if(HIP_EP_LOOM_SCHEDULE_DIR STREQUAL
   "${CMAKE_CURRENT_SOURCE_DIR}/Ops/MatmulPacked/Tuning")
  set(HIP_EP_LOOM_SCHEDULE_DIR "${_matmul_schedules}" CACHE PATH
      "${_matmul_schedule_doc}" FORCE)
endif()
set(HIP_EP_LOOM_SCHEDULE_DIR "${_matmul_schedules}" CACHE PATH
    "${_matmul_schedule_doc}")
if(NOT IS_DIRECTORY "${HIP_EP_LOOM_SCHEDULE_DIR}")
  message(FATAL_ERROR
    "HIP_EP_LOOM_SCHEDULE_DIR=${HIP_EP_LOOM_SCHEDULE_DIR} is not a directory. "
    "Point it at a directory of <processor>.lut.json schedule tables, such as "
    "${_matmul_schedules}.")
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_matmul_schedule_generator}/schedule_library.py"
  "${_matmul_schedule_generator}/schedule_table.py"
  "${_matmul_schedule_generator}/schedule_encodings.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/Formats/Formats.def")

# The package directory holds only the files written below. A recipe packaged
# there could collide with a generated file, or be deleted with the stale
# preference libraries.
foreach(_path IN LISTS _loom_inputs)
  string(FIND "${_path}" "${_matmul_schedule_package}/" _position)
  if(_position EQUAL 0)
    message(FATAL_ERROR
      "Loom recipe ${_path} is in ${_matmul_schedule_package}/, which holds "
      "only packed matmul's generated schedule files")
  endif()
endforeach()

foreach(_processor IN LISTS HIP_LOOM_PROCESSORS)
  set(_rules "${_matmul_schedule_package}/${_processor}_rules.loom")
  set(_table "${_matmul_schedule_package}/${_processor}.lut.json")
  foreach(_path IN ITEMS "${_rules}" "${_table}"
                         "${_matmul_schedule_package}/${_processor}_f16.loom"
                         "${_matmul_schedule_package}/${_processor}_f32.loom")
    if("${_path}" IN_LIST _loom_inputs)
      message(FATAL_ERROR "Loom schedule file ${_path} is packaged twice")
    endif()
  endforeach()

  # Hand-written preferences: <processor>.rules.loom when present, otherwise
  # the neutral defaults.
  set(_source_rules "${HIP_EP_LOOM_SCHEDULE_DIR}/${_processor}.rules.loom")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_source_rules}")
  if(NOT EXISTS "${_source_rules}")
    set(_source_rules
      "${_matmul_operator}/Recipes/matmul/schedules/packed_preferences.loom")
  endif()
  configure_file("${_source_rules}" "${HIP_LOOM_PACKAGE_DIR}/${_rules}" COPYONLY)
  list(APPEND _loom_inputs "${_rules}")

  set(_source_table "${HIP_EP_LOOM_SCHEDULE_DIR}/${_processor}.lut.json")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_source_table}")
  if(EXISTS "${_source_table}")
    configure_file("${_source_table}" "${HIP_LOOM_PACKAGE_DIR}/${_table}"
                   COPYONLY)
  else()
    message(STATUS "Loom: no schedule table for ${_processor}; using an empty one")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -B "${_matmul_schedule_generator}/schedule_table.py"
              --empty --processor "${_processor}"
              --output "${HIP_LOOM_PACKAGE_DIR}/${_table}"
      COMMAND_ERROR_IS_FATAL ANY)
  endif()

  # One format-blind preference library per output storage.
  file(GLOB _stale
       "${HIP_LOOM_PACKAGE_DIR}/${_matmul_schedule_package}/${_processor}_f16*.loom"
       "${HIP_LOOM_PACKAGE_DIR}/${_matmul_schedule_package}/${_processor}_f32*.loom")
  if(_stale)
    file(REMOVE ${_stale})
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B "${_matmul_schedule_generator}/schedule_library.py"
            "${HIP_LOOM_PACKAGE_DIR}/${_table}" --processor "${_processor}"
            --output-dir "${HIP_LOOM_PACKAGE_DIR}/${_matmul_schedule_package}"
    COMMAND_ERROR_IS_FATAL ANY)
  file(GLOB _libraries RELATIVE "${HIP_LOOM_PACKAGE_DIR}"
       "${HIP_LOOM_PACKAGE_DIR}/${_matmul_schedule_package}/${_processor}_f16.loom"
       "${HIP_LOOM_PACKAGE_DIR}/${_matmul_schedule_package}/${_processor}_f32.loom")
  list(APPEND _loom_inputs "${_table}" ${_libraries})
endforeach()
