##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

#=============================================================================
# Options unit tests (GPU-free): the table rules. Plain main() (no GTest),
# matching the other unit tests. Included from test/unit/CMakeLists.txt.
#=============================================================================

message(STATUS "Configuring Options unit tests")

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
