// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics | FileCheck %s

// A Mamba-2 scan (one decay a head, one snapshot): hip.ssm_scan into the
// packed row of the outputs and the sequences' final states, 2 * 4 * 8 +
// 1 * 4 * 8 * 16 values for two tokens.

// CHECK-LABEL: func.func @scan(
// CHECK: %[[OUT:.*]] = tensor.empty() : tensor<1x1x1x576xf32>
// CHECK: hip.ssm_scan(%arg0) ins(%arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7
// CHECK-SAME: outs(%[[OUT]] : tensor<1x1x1x576xf32>)
// CHECK-NOT: ggml.
func.func @scan(%state: tensor<3x4x8x16xf32>, %x: tensor<1x2x4x8xf32>,
                %dt: tensor<1x1x2x4xf32>, %a: tensor<1x1x4x1xf32>,
                %b: tensor<1x2x2x16xf32>, %c: tensor<1x2x2x16xf32>,
                %ids: tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32> {
  %0 = ggml.ssm_scan %state, %x, %dt, %a, %b, %c, %ids
    {state_snapshot_count = 1 : i64}
    : (tensor<3x4x8x16xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x4xf32>,
       tensor<1x1x4x1xf32>, tensor<1x2x2x16xf32>, tensor<1x2x2x16xf32>,
       tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32>
  return %0 : tensor<1x1x1x576xf32>
}

// -----

// dt as the sum of a value and one bias a head: the scan adds the bias.

// CHECK-LABEL: func.func @scan_dt_bias(
// CHECK-NOT: hip.add
// CHECK: hip.ssm_scan(%arg0) ins(%arg1, %arg2, %arg3, %arg5, %arg6, %arg7, %arg8
// CHECK-SAME: dt_bias(
// CHECK-NOT: ggml.
func.func @scan_dt_bias(%state: tensor<3x4x8x16xf32>, %x: tensor<1x2x4x8xf32>,
                        %dt: tensor<1x1x2x4xf32>, %bias: tensor<1x1x1x4xf32>,
                        %a: tensor<1x1x4x1xf32>,
                        %b: tensor<1x2x2x16xf32>, %c: tensor<1x2x2x16xf32>,
                        %ids: tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32> {
  %biased = ggml.add %dt, %bias
    : (tensor<1x1x2x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x1x2x4xf32>
  %0 = ggml.ssm_scan %state, %x, %biased, %a, %b, %c, %ids
    {state_snapshot_count = 1 : i64}
    : (tensor<3x4x8x16xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x4xf32>,
       tensor<1x1x4x1xf32>, tensor<1x2x2x16xf32>, tensor<1x2x2x16xf32>,
       tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32>
  return %0 : tensor<1x1x1x576xf32>
}

// -----

// Mamba-1's decay a state channel has no kernel.

func.func @per_channel(%state: tensor<3x4x8x16xf32>, %x: tensor<1x2x4x8xf32>,
                       %dt: tensor<1x1x2x4xf32>, %a: tensor<1x1x4x16xf32>,
                       %b: tensor<1x2x2x16xf32>, %c: tensor<1x2x2x16xf32>,
                       %ids: tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32> {
  // expected-error @below {{HIP lowering takes one decay a head}}
  // expected-error @below {{failed to legalize operation 'ggml.ssm_scan'}}
  %0 = ggml.ssm_scan %state, %x, %dt, %a, %b, %c, %ids
    {state_snapshot_count = 1 : i64}
    : (tensor<3x4x8x16xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x4xf32>,
       tensor<1x1x4x16xf32>, tensor<1x2x2x16xf32>, tensor<1x2x2x16xf32>,
       tensor<1x1x1x1xi32>) -> tensor<1x1x1x576xf32>
  return %0 : tensor<1x1x1x576xf32>
}
