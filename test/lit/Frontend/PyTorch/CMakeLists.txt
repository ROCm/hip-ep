##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# End-to-end test of the hipep_pytorch C ABI. It compiles Torch MLIR, runs it
# on a GPU and so needs the real HIP runtime.
if(NOT TARGET hipep_pytorch)
  return()
endif()

find_package(hip CONFIG REQUIRED)
add_executable(test-pytorch-c-abi test_c_abi.cpp)
target_compile_features(test-pytorch-c-abi PRIVATE cxx_std_17)
target_include_directories(test-pytorch-c-abi PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(test-pytorch-c-abi PRIVATE hipep_pytorch hip::host)
set_target_properties(test-pytorch-c-abi PROPERTIES FOLDER "pytorch-tests")
add_test(NAME PyTorchCAbiTest COMMAND test-pytorch-c-abi)
