##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

message(STATUS "Building Options Library")

# Hardware targets, optimisation levels and options. Strict layers:
#   - passes know only their parameters;
#   - the orchestrator knows only the OptionSet (HipOptions);
#   - the resolver (HipOptionsResolver) turns a hardware target, an
#     optimisation level and a user request into one OptionSet and a separate
#     CodegenTarget.
# The tables are YAML (data/); the option-gen tool checks them and generates
# the C++ at build time, so a broken table fails the build at its line.

# --- Vocabulary shared by the resolver and the orchestrator ------------------
# Its own object library so that option-gen, which the generated headers
# depend on, can reuse the value parsing without depending on HipOptions.
add_library(HipOptionsValue OBJECT Value.cpp)
target_include_directories(HipOptionsValue PUBLIC
  ${CMAKE_SOURCE_DIR}/include
)

# --- Table rules --------------------------------------------------------------
# Plain C++ used by option-gen at build time. Tables.h, the checked model,
# lives next to it and is not on any other target's include path except the
# resolver's.
add_library(HipOptionsTables STATIC tables/TableBuilder.cpp)
target_include_directories(HipOptionsTables PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/tables
)
target_link_libraries(HipOptionsTables PUBLIC HipOptionsValue)

# --- Generated tables ---------------------------------------------------------
# option-gen writes two files, to two places on purpose: Keys.h is public (the
# orchestrator uses it), TablesData.inc is resolver-private because hardware
# targets and optimisation levels live there.
file(GLOB HIP_OPTION_FILES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/data/options/*.yaml)
set(HIP_OPTION_HARDWARE_FILE ${CMAKE_CURRENT_SOURCE_DIR}/data/hardware.yaml)
set(HIP_OPTION_KEYS_HEADER ${CMAKE_BINARY_DIR}/include/hip/Options/Keys.h)
set(HIP_OPTION_TABLES_INC ${CMAKE_CURRENT_BINARY_DIR}/TablesData.inc)

add_custom_command(
  OUTPUT ${HIP_OPTION_TABLES_INC} ${HIP_OPTION_KEYS_HEADER}
  COMMAND ${CMAKE_COMMAND} -E make_directory
          ${CMAKE_BINARY_DIR}/include/hip/Options
  COMMAND option-gen ${HIP_OPTION_TABLES_INC} ${HIP_OPTION_KEYS_HEADER}
          ${HIP_OPTION_HARDWARE_FILE} ${HIP_OPTION_FILES}
  DEPENDS option-gen ${HIP_OPTION_HARDWARE_FILE} ${HIP_OPTION_FILES}
  COMMENT "Checking the option tables"
  VERBATIM
)
add_custom_target(HipOptionsGen
  DEPENDS ${HIP_OPTION_TABLES_INC} ${HIP_OPTION_KEYS_HEADER})

# --- HipOptions: what the orchestrator may include ---------------------------
add_library(HipOptions STATIC $<TARGET_OBJECTS:HipOptionsValue>)
target_include_directories(HipOptions PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include   # hip/Options/Keys.h
)
add_dependencies(HipOptions HipOptionsGen)

# --- HipOptionsResolver: knows hardware targets, optimisation levels, input --
# Linked by the driver and by front ends only. Resolver.h and the legacy
# translation are public to those; the table model and generated data stay
# private, so no consumer can reach hardware or optimisation levels through
# them.
add_library(HipOptionsResolver STATIC
  resolver/Resolver.cpp
  resolver/TablePrinter.cpp
  legacy/LegacyEnvironment.cpp
)
target_include_directories(HipOptionsResolver
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/resolver
    ${CMAKE_CURRENT_SOURCE_DIR}/legacy
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tables
    ${CMAKE_CURRENT_BINARY_DIR}   # TablesData.inc
)
target_link_libraries(HipOptionsResolver PUBLIC HipOptions)
add_dependencies(HipOptionsResolver HipOptionsGen)
