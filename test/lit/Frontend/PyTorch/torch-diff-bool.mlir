// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: diff bool.
// CHECK-LABEL: func.func @diff(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xi1>, tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: return {{.*}} : tensor<2x3xi1>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @xor(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xi1>, tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: return {{.*}} : tensor<2x3xi1>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @bitwise_xor(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xi1>, tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: return {{.*}} : tensor<2x3xi1>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @xor_broadcast(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xi1>, tensor<1x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<2x3xi1>) outs({{.*}} : tensor<2x3xi1>) : tensor<2x3xi1>
// CHECK: return {{.*}} : tensor<2x3xi1>
// CHECK-NOT: torch.
// The Boolean binary lowerings take any rank; which ranks have a kernel is the
// runtime's to report.
// CHECK-LABEL: func.func @xor_rank5(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x1x2x1x2xi1>, tensor<2x1x2x1x2xi1>) outs({{.*}} : tensor<2x1x2x1x2xi1>) : tensor<2x1x2x1x2xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<2x1x2x1x2xi1>) outs({{.*}} : tensor<2x1x2x1x2xi1>) : tensor<2x1x2x1x2xi1>
// CHECK: return {{.*}} : tensor<2x1x2x1x2xi1>
// CHECK-NOT: torch.

module {
  func.func @diff(%x: !torch.vtensor<[2,4],i1>) -> !torch.vtensor<[2,3],i1> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[2,4],i1>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @xor(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[2,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.logical_xor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @bitwise_xor(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[2,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.bitwise_xor.Tensor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @xor_broadcast(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[1,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.logical_xor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[1,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @xor_rank5(%a: !torch.vtensor<[2,1,2,1,2],i1>, %b: !torch.vtensor<[2,1,2,1,2],i1>) -> !torch.vtensor<[2,1,2,1,2],i1> {
    %out = torch.aten.logical_xor %a, %b : !torch.vtensor<[2,1,2,1,2],i1>, !torch.vtensor<[2,1,2,1,2],i1> -> !torch.vtensor<[2,1,2,1,2],i1>
    return %out : !torch.vtensor<[2,1,2,1,2],i1>
  }
}
