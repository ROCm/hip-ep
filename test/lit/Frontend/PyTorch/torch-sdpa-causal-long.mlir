// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The causal mask is built on the device, so a long sequence must not expand
// into a quadratic host constant. A trilu broadcasts a single -inf into the
// additive mask: comparing broadcast row and column ranges would make the
// runtime expand both INT64 ranges to the full score shape in its workspace.
// CHECK-LABEL: func.func @long_causal(
// CHECK-NOT: dense<{{.*}}true
// CHECK-NOT: hip.range
// CHECK-NOT: hip.less
// CHECK: [[NEGINF:%.*]] = hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.trilu({{.*}}) ins([[NEGINF]] : tensor<f32>) outs({{.*}} : tensor<32768x32768xf32>) {k = 1 : si64} : tensor<32768x32768xf32>
// CHECK-NOT: hip.range
// CHECK-NOT: hip.less
func.func @long_causal(%q: !torch.vtensor<[1,1,32768,8],f16>, %k: !torch.vtensor<[1,1,32768,8],f16>, %v: !torch.vtensor<[1,1,32768,8],f16>) -> !torch.vtensor<[1,1,32768,8],f16> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %dropout = torch.constant.float 0.0
  %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %true, %none, %false : !torch.vtensor<[1,1,32768,8],f16>, !torch.vtensor<[1,1,32768,8],f16>, !torch.vtensor<[1,1,32768,8],f16>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,1,32768,8],f16>
  return %out : !torch.vtensor<[1,1,32768,8],f16>
}
