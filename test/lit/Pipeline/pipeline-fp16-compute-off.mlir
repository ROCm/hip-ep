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
// ON-LABEL: func.func @main_graph
// ON-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
// ON-NEXT: %[[IN_EMPTY:.*]] = tensor.empty() : tensor<1x3x8x8xf16>
// ON-NEXT: %[[X_F16:.*]] = hip.cast(%[[CTX]]) ins(%[[X]] : tensor<1x3x8x8xf32>) outs(%[[IN_EMPTY]] : tensor<1x3x8x8xf16>) {to = 10 : i64} : tensor<1x3x8x8xf16>
// ON-NEXT: %[[W:.*]] = hip.constant {serialization_order = 0 : i64, value = dense<5.000000e-01> : tensor<4x3x1x1xf16>} : tensor<4x3x1x1xf16>
// ON-NEXT: %[[CONV_EMPTY:.*]] = tensor.empty() : tensor<1x4x8x8xf16>
// ON-NEXT: %[[CONV:.*]] = hip.conv(%[[CTX]]) ins(%[[X_F16]], %[[W]] : tensor<1x3x8x8xf16>, tensor<4x3x1x1xf16>) outs(%[[CONV_EMPTY]] : tensor<1x4x8x8xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x8x8xf16>
// ON-NEXT: %[[OUT_EMPTY:.*]] = tensor.empty() : tensor<1x4x8x8xf32>
// ON-NEXT: %[[OUT:.*]] = hip.cast(%[[CTX]]) ins(%[[CONV]] : tensor<1x4x8x8xf16>) outs(%[[OUT_EMPTY]] : tensor<1x4x8x8xf32>) {to = 1 : i64} : tensor<1x4x8x8xf32>
// ON-NEXT: return %[[OUT]] : tensor<1x4x8x8xf32>
// ON-NEXT: }
module {
  func.func @main_graph(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}
