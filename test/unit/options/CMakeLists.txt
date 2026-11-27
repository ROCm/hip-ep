##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

#=============================================================================
# Options unit tests (GPU-free): the table rules, the resolver, and the
# translation of the legacy environment. Plain main() (no GTest), matching
# the other unit tests. Include from test/unit/CMakeLists.txt with
# add_subdirectory(options).
#=============================================================================

message(STATUS "Configuring Options unit tests")

# Both tests include the resolver's private headers, which is why they link
# HipOptionsResolver; the orchestrator never does.
add_executable(test-options-resolver resolver_test.cpp)
target_link_libraries(test-options-resolver PRIVATE HipOptionsResolver)
add_test(NAME OptionsResolverUnit COMMAND test-options-resolver)

add_executable(test-options-legacy legacy_test.cpp)
target_link_libraries(test-options-legacy PRIVATE HipOptionsResolver)
add_test(NAME OptionsLegacyUnit COMMAND test-options-legacy)

# Every rule of option-gen rejects a table that breaks it, and accepts the
# real tables.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME OptionsTableRules
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_table_rules.py
            $<TARGET_FILE:option-gen>
            ${CMAKE_SOURCE_DIR}/lib/Options/data
  )
endif()

# --- Boundaries ----------------------------------------------------------------
# The orchestrator sees options and nothing else. Each probe is code placed
# where the orchestrator sits (it links HipCompilerOrchestrator, exactly as
# the orchestrator does) that tries to reach across a boundary, and it must
# fail to compile for the expected reason. A probe is built only by its own
# test; the regular expression is the compiler's "header not found" or
# "private member" diagnostic (MSVC, GCC, Clang). The probes build in the
# shared tree, so they run serially.
function(hip_options_boundary_probe probe reason)
  add_library(probe_${probe} OBJECT EXCLUDE_FROM_ALL boundary/${probe}.cpp)
  target_link_libraries(probe_${probe} PRIVATE HipCompilerOrchestrator)
  add_test(NAME OptionsBoundary_${probe}
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
            --config $<CONFIG> --target probe_${probe})
  set_tests_properties(OptionsBoundary_${probe} PROPERTIES
    PASS_REGULAR_EXPRESSION "${reason}" RUN_SERIAL TRUE)
endfunction()
set(hip_options_missing_header "C1083|No such file|file not found")
set(hip_options_private_member
    "C2248|is private|private within|private constructor|inaccessible")
hip_options_boundary_probe(orchestrator_includes_resolver
                           "${hip_options_missing_header}")
hip_options_boundary_probe(orchestrator_includes_tables
                           "${hip_options_missing_header}")
hip_options_boundary_probe(orchestrator_constructs_option_set
                           "${hip_options_private_member}")

# Passes, conversions, targets and the orchestrator read no environment:
# hardware and options reach a pass only as parameters.
if(Python3_Interpreter_FOUND)
  add_test(NAME OptionsNoEnvironmentReads
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_no_environment_reads.py
            ${CMAKE_SOURCE_DIR}
  )
endif()
