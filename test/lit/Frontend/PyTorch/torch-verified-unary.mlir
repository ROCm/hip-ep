// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: verified unary.
// CHECK-LABEL: func.func @atan_f32(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.atan([[CTX]]) ins({{.*}} : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: return {{.*}} : tensor<2x3xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @atan_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.atan([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @exp_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @sin_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.sin([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @cos_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cos([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @tanh_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.tanh([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @tanh_bf16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.tanh([[CTX]]) ins({{.*}} : tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK: return {{.*}} : tensor<2x3xbf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @erf_f16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.erf([[CTX]]) ins({{.*}} : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @erf_bf16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.erf([[CTX]]) ins({{.*}} : tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK: return {{.*}} : tensor<2x3xbf16>
// CHECK-NOT: torch.

module {
  func.func @atan_f32(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %r = torch.aten.atan %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @atan_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.atan %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @exp_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.exp %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @sin_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.sin %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @cos_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.cos %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @tanh_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.tanh %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @tanh_bf16(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %r = torch.aten.tanh %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %r : !torch.vtensor<[2,3],bf16>
  }
  func.func @erf_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.erf %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @erf_bf16(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %r = torch.aten.erf %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %r : !torch.vtensor<[2,3],bf16>
  }
}
