// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// rocmlir_precision defaults to fp32: the shipped ONNX-to-HIP pipeline does not
// contain onnx-fp16-compute, so an fp32 model lowers with no f16 tensor and no
// cast. The opt-in pass is the only way f16 compute enters an fp32 graph.
// The second RUN line shows what the pass changes for the same model, through
// the HIP conversion: f16 conv and the two graph-boundary casts.
// ============================================================================

// RUN: hip-mlir-opt --onnx-to-hip-pipeline %s | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --onnx-fp16-compute --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s --check-prefix=ON

// OFF-NOT: f16
// OFF-NOT: hip.cast
// ON: hip.cast
// ON: hip.conv
// ON-SAME: f16
module {
  func.func @main_graph(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}
