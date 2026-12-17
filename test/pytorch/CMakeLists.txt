##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_executable(test-pytorch-target-dialects TargetDialectsTest.cpp)
target_compile_features(test-pytorch-target-dialects PRIVATE cxx_std_17)
target_link_libraries(test-pytorch-target-dialects PRIVATE
  HipTorchToHip
  HipDialectIR
  MLIRParser
  MLIRPass
)
add_test(NAME HipPyTorch.TargetDialects
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/conv-target.mlir"
)
add_test(NAME HipPyTorch.ParseConv2d
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-conv2d.mlir"
)
add_test(NAME HipPyTorch.ParseDecode
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-decode.mlir"
)
add_test(NAME HipPyTorch.RejectInvalidTorchIR
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-invalid.mlir" "type of return operand"
)
add_test(NAME HipPyTorch.RejectUnsupportedOperation
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-unsupported.mlir" --reject-lowering
    "failed to legalize operation 'torch.aten.expm1'"
)
add_test(NAME HipPyTorch.RejectStaleImporterPolicy
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-stale-import-policy.mlir" --reject-lowering
    "Torch importer keep-whole digest does not match this frontend"
)

set_tests_properties(
  HipPyTorch.TargetDialects
  HipPyTorch.ParseConv2d
  HipPyTorch.ParseDecode
  HipPyTorch.RejectInvalidTorchIR
  HipPyTorch.RejectUnsupportedOperation
  HipPyTorch.RejectStaleImporterPolicy
  PROPERTIES LABELS pytorch)
