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
