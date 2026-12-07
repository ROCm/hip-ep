// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.GroupNormalization with the per-channel Mul, Add and SiLU that follow
// it becomes one hip.group_norm (NativeGroupNormTailFusion in
// GroupNormDecompositionFusion.cpp).
//
// 1. Schema 18 as exporters write it: per-group ones and zeros, then
//    Mul(gamma), Add(beta) and SiLU
// 2. Per-group constants other than (1, 0), folded with gamma and beta
// 3. Per-group constants and no tail: each value repeated for its channels
// 4. Per-channel scale and bias known at run time, then SiLU
// 5. Per-channel (1, 0) and a gamma known at run time
// 6. Per-channel run-time scale and bias, then a Mul: the Mul stays
// 7. The norm has a second reader: the Mul stays
// 8. The folded f16 scale overflows: the per-group form stays unconverted
// 9. Per-group scale known at run time stays unconverted

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @exported_schema18(%x: tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32> {
    %ones = "onnx.Constant"() {value = dense<1.0> : tensor<4xf32>} : () -> tensor<4xf32>
    %zeros = "onnx.Constant"() {value = dense<0.0> : tensor<4xf32>} : () -> tensor<4xf32>
    %gamma = "onnx.Constant"() {value = dense<[[[1.0]], [[2.0]], [[3.0]], [[4.0]], [[5.0]], [[6.0]], [[7.0]], [[8.0]]]> : tensor<8x1x1xf32>} : () -> tensor<8x1x1xf32>
    %beta = "onnx.Constant"() {value = dense<0.5> : tensor<8x1x1xf32>} : () -> tensor<8x1x1xf32>
    %n = "onnx.GroupNormalization"(%x, %ones, %zeros) {num_groups = 4 : si64, epsilon = 1.0E-6 : f32}
        : (tensor<?x8x?x?xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<?x8x?x?xf32>
    %m = "onnx.Mul"(%n, %gamma) : (tensor<?x8x?x?xf32>, tensor<8x1x1xf32>) -> tensor<?x8x?x?xf32>
    %a = "onnx.Add"(%m, %beta) : (tensor<?x8x?x?xf32>, tensor<8x1x1xf32>) -> tensor<?x8x?x?xf32>
    %sg = "onnx.Sigmoid"(%a) : (tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.Mul"(%a, %sg) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @exported_schema18
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x?x?xf32>)
  // CHECK-DAG: %[[GAMMA:.*]] = hip.constant {{.*}}dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  // CHECK-DAG: %[[BETA:.*]] = hip.constant {{.*}}dense<5.000000e-01> : tensor<8xf32>
  // CHECK-NOT: onnx.GroupNormalization
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[GAMMA]], %[[BETA]] :
  // CHECK-SAME: activation = 1
  // CHECK-SAME: epsilon = 9.99999997E-7
  // CHECK-SAME: groups = 4
  // CHECK-NOT: hip.mul
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.sigmoid
  // CHECK: return %[[Y]]

  func.func @per_group_folded(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %scale = "onnx.Constant"() {value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %bias = "onnx.Constant"() {value = dense<[0.5, -0.5, 0.25, 0.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %gamma = "onnx.Constant"() {value = dense<[[[1.0]], [[2.0]], [[1.0]], [[2.0]], [[1.0]], [[2.0]], [[1.0]], [[2.0]]]> : tensor<8x1x1xf32>} : () -> tensor<8x1x1xf32>
    %beta = "onnx.Constant"() {value = dense<0.25> : tensor<1x8x1x1xf32>} : () -> tensor<1x8x1x1xf32>
    %n = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    %m = "onnx.Mul"(%gamma, %n) : (tensor<8x1x1xf32>, tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    %y = "onnx.Add"(%m, %beta) : (tensor<1x8x4x4xf32>, tensor<1x8x1x1xf32>) -> tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // gamma * scale[g], and gamma * bias[g] + beta.
  // CHECK-LABEL: func.func @per_group_folded
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x4x4xf32>)
  // CHECK-DAG: %[[GAMMA:.*]] = hip.constant {{.*}}dense<[1.000000e+00, 2.000000e+00, 2.000000e+00, 4.000000e+00, 3.000000e+00, 6.000000e+00, 4.000000e+00, 8.000000e+00]> : tensor<8xf32>
  // CHECK-DAG: %[[BETA:.*]] = hip.constant {{.*}}dense<[7.500000e-01, 1.250000e+00, -2.500000e-01, -7.500000e-01, 5.000000e-01, 7.500000e-01, 2.500000e-01, 2.500000e-01]> : tensor<8xf32>
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[GAMMA]], %[[BETA]] :
  // CHECK-SAME: groups = 4
  // CHECK-NOT: hip.mul
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  func.func @per_group_no_tail(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %scale = "onnx.Constant"() {value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %bias = "onnx.Constant"() {value = dense<[0.5, -0.5, 0.25, 0.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %y = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @per_group_no_tail
  // CHECK-DAG: %[[GAMMA:.*]] = hip.constant {{.*}}dense<[1.000000e+00, 1.000000e+00, 2.000000e+00, 2.000000e+00, 3.000000e+00, 3.000000e+00, 4.000000e+00, 4.000000e+00]> : tensor<8xf32>
  // CHECK-DAG: %[[BETA:.*]] = hip.constant {{.*}}dense<[5.000000e-01, 5.000000e-01, -5.000000e-01, -5.000000e-01, 2.500000e-01, 2.500000e-01, 0.000000e+00, 0.000000e+00]> : tensor<8xf32>
  // CHECK-NOT: onnx.GroupNormalization
  // CHECK: hip.group_norm(%{{.*}}) ins(%{{.*}}, %[[GAMMA]], %[[BETA]] :
  // CHECK-SAME: groups = 4

  func.func @per_channel_runtime_silu(%x: tensor<1x8x4x4xf16>, %scale: tensor<8xf16>,
                                      %bias: tensor<8xf16>) -> tensor<1x8x4x4xf16> {
    %n = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x8x4x4xf16>
    %sg = "onnx.Sigmoid"(%n) : (tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
    %y = "onnx.Mul"(%sg, %n) : (tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
    return %y : tensor<1x8x4x4xf16>
  }

  // CHECK-LABEL: func.func @per_channel_runtime_silu
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x4x4xf16>, %[[S:.*]]: tensor<8xf16>, %[[B:.*]]: tensor<8xf16>)
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[B]] :
  // CHECK-SAME: activation = 1
  // CHECK-NOT: hip.sigmoid
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  func.func @per_channel_runtime_gamma(%x: tensor<1x8x4x4xf32>, %gamma: tensor<8x1x1xf32>) -> tensor<1x8x4x4xf32> {
    %ones = "onnx.Constant"() {value = dense<1.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %zeros = "onnx.Constant"() {value = dense<0.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %n = "onnx.GroupNormalization"(%x, %ones, %zeros) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
    %y = "onnx.Mul"(%n, %gamma) : (tensor<1x8x4x4xf32>, tensor<8x1x1xf32>) -> tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // The [8, 1, 1] gamma becomes the [8] scale through a reshape.
  // CHECK-LABEL: func.func @per_channel_runtime_gamma
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x4x4xf32>, %[[G:.*]]: tensor<8x1x1xf32>)
  // CHECK: %[[GAMMA:.*]] = tensor.collapse_shape %[[G]]
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[GAMMA]], %{{.*}} :
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  func.func @runtime_scale_mul_kept(%x: tensor<1x8x4x4xf32>, %scale: tensor<8xf32>,
                                    %bias: tensor<8xf32>) -> tensor<1x8x4x4xf32> {
    %gamma = "onnx.Constant"() {value = dense<2.0> : tensor<8x1x1xf32>} : () -> tensor<8x1x1xf32>
    %n = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
    %y = "onnx.Mul"(%n, %gamma) : (tensor<1x8x4x4xf32>, tensor<8x1x1xf32>) -> tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @runtime_scale_mul_kept
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x4x4xf32>, %[[S:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<8xf32>)
  // CHECK: %[[N:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[B]] :
  // CHECK: hip.mul(%[[CTX]]) ins(%[[N]],

  func.func @second_reader_kept(%x: tensor<1x8x4x4xf32>) -> (tensor<1x8x4x4xf32>, tensor<1x8x4x4xf32>) {
    %ones = "onnx.Constant"() {value = dense<1.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %zeros = "onnx.Constant"() {value = dense<0.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %gamma = "onnx.Constant"() {value = dense<2.0> : tensor<8x1x1xf32>} : () -> tensor<8x1x1xf32>
    %n = "onnx.GroupNormalization"(%x, %ones, %zeros) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
    %y = "onnx.Mul"(%n, %gamma) : (tensor<1x8x4x4xf32>, tensor<8x1x1xf32>) -> tensor<1x8x4x4xf32>
    return %y, %n : tensor<1x8x4x4xf32>, tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @second_reader_kept
  // CHECK: %[[N:.*]] = hip.group_norm
  // CHECK: %[[Y:.*]] = hip.mul(%{{.*}}) ins(%[[N]],
  // CHECK: return %[[Y]], %[[N]]

  func.func @folded_overflow_f16(%x: tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16> {
    %scale = "onnx.Constant"() {value = dense<256.0> : tensor<4xf16>} : () -> tensor<4xf16>
    %bias = "onnx.Constant"() {value = dense<0.0> : tensor<4xf16>} : () -> tensor<4xf16>
    %gamma = "onnx.Constant"() {value = dense<256.0> : tensor<8x1x1xf16>} : () -> tensor<8x1x1xf16>
    %n = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf16>, tensor<4xf16>, tensor<4xf16>) -> tensor<1x8x4x4xf16>
    %y = "onnx.Mul"(%n, %gamma) : (tensor<1x8x4x4xf16>, tensor<8x1x1xf16>) -> tensor<1x8x4x4xf16>
    return %y : tensor<1x8x4x4xf16>
  }

  // 256 * 256 is not an f16 value. Per-group scales have no other
  // conversion, so the norm stays an ONNX op, as before this pattern.
  // CHECK-LABEL: func.func @folded_overflow_f16
  // CHECK: onnx.GroupNormalization
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.mul

  func.func @per_group_runtime_kept(%x: tensor<1x8x4x4xf32>, %scale: tensor<4xf32>,
                                    %bias: tensor<4xf32>) -> tensor<1x8x4x4xf32> {
    %n = "onnx.GroupNormalization"(%x, %scale, %bias) {num_groups = 4 : si64}
        : (tensor<1x8x4x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    %sg = "onnx.Sigmoid"(%n) : (tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    %y = "onnx.Mul"(%n, %sg) : (tensor<1x8x4x4xf32>, tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @per_group_runtime_kept
  // CHECK: onnx.GroupNormalization
  // CHECK-NOT: hip.group_norm
}
