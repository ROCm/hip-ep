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
# Strict mode turns a graph that silently falls back to the CPU into a failure.
add_test(NAME PyTorchCAbiDynamicStrict COMMAND test-pytorch-c-abi)
set_tests_properties(PyTorchCAbiDynamicStrict PROPERTIES
  ENVIRONMENT "HIPDNN_EP_STRICT=1")

# Host-side argument validation of the paged attention calls. It decides every
# case before a HIP device or the kernel library is touched, so it needs no GPU.
add_executable(test-pytorch-paged-attention-abi test_paged_attention_abi.cpp)
target_compile_features(test-pytorch-paged-attention-abi PRIVATE cxx_std_17)
target_include_directories(test-pytorch-paged-attention-abi PRIVATE
  "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(test-pytorch-paged-attention-abi PRIVATE hipep_pytorch)
set_target_properties(test-pytorch-paged-attention-abi PROPERTIES
  FOLDER "pytorch-tests")
add_test(NAME PyTorchPagedAttentionAbiTest
  COMMAND test-pytorch-paged-attention-abi)

# GPU-free checks of the pytorch_hip binding against the source package.
# They need PyTorch, which the build environment may lack.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pytest, torch"
    RESULT_VARIABLE _pytorch_python_rc
    OUTPUT_QUIET ERROR_QUIET)
endif()
if(Python3_Interpreter_FOUND AND _pytorch_python_rc EQUAL 0)
  add_test(NAME PyTorchPythonUnit
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            test_backend.py test_export.py test_native.py test_dynamic.py
            test_attention.py test_vllm.py
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/test/pytorch/python")
  set_tests_properties(PyTorchPythonUnit PROPERTIES ENVIRONMENT
    "PYTHONPATH=${PROJECT_SOURCE_DIR}/python;PYTHONDONTWRITEBYTECODE=1")
else()
  message(STATUS "PyTorchPythonUnit skipped: ${Python3_EXECUTABLE} lacks torch or pytest")
endif()
