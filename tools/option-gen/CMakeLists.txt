##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Checks the option tables (lib/Options/data) and generates the C++ the
# options library is built from. Runs at build time, so it only needs
# LLVMSupport (YAML parser) and the table rules.
add_executable(option-gen
  OptionGen.cpp
  $<TARGET_OBJECTS:HipOptionsValue>
)
target_include_directories(option-gen SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_link_libraries(option-gen PRIVATE HipOptionsTables LLVMSupport)
