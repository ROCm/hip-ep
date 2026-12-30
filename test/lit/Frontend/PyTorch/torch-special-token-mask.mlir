// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: special token mask.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<false> : tensor<1x11xi1>} : tensor<1x11xi1>
// CHECK: hip.constant {value = dense<101> : tensor<i64>} : tensor<i64>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi64>, tensor<i64>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi1>, tensor<1x11xi1>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.constant {value = dense<102> : tensor<i64>} : tensor<i64>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi64>, tensor<i64>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi1>, tensor<1x11xi1>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.constant {value = dense<1012> : tensor<i64>} : tensor<i64>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi64>, tensor<i64>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi1>, tensor<1x11xi1>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.constant {value = dense<1029> : tensor<i64>} : tensor<i64>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi64>, tensor<i64>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11xi1>, tensor<1x11xi1>) outs({{.*}} : tensor<1x11xi1>) : tensor<1x11xi1>
// CHECK: return {{.*}} : tensor<1x11xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%arg0: !torch.vtensor<[1,11],si64>) -> !torch.vtensor<[1,11],i1> {
    %0 = torch.vtensor.literal(dense<false> : tensor<1x11xi1>) : !torch.vtensor<[1,11],i1>
    %none = torch.constant.none
    %int1029 = torch.constant.int 1029
    %int1012 = torch.constant.int 1012
    %int102 = torch.constant.int 102
    %int101 = torch.constant.int 101
    %false = torch.constant.bool false
    %int0 = torch.constant.int 0
    %int6 = torch.constant.int 6
    %int1 = torch.constant.int 1
    %int11 = torch.constant.int 11
    %1 = torch.prim.ListConstruct %int1, %int11 : (!torch.int, !torch.int) -> !torch.list<int>
    %cuda3A0 = torch.constant.device "cuda:0"
    %2 = torch.aten.empty.memory_format %1, %int6, %int0, %cuda3A0, %false, %none : !torch.list<int>, !torch.int, !torch.int, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[1,11],f32>
    %3 = torch.aten.eq.Scalar %arg0, %int101 : !torch.vtensor<[1,11],si64>, !torch.int -> !torch.vtensor<[1,11],i1>
    %4 = torch.aten.logical_or %0, %3 : !torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11],i1> -> !torch.vtensor<[1,11],i1>
    %5 = torch.aten.eq.Scalar %arg0, %int102 : !torch.vtensor<[1,11],si64>, !torch.int -> !torch.vtensor<[1,11],i1>
    %6 = torch.aten.logical_or %4, %5 : !torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11],i1> -> !torch.vtensor<[1,11],i1>
    %7 = torch.aten.eq.Scalar %arg0, %int1012 : !torch.vtensor<[1,11],si64>, !torch.int -> !torch.vtensor<[1,11],i1>
    %8 = torch.aten.logical_or %6, %7 : !torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11],i1> -> !torch.vtensor<[1,11],i1>
    %9 = torch.aten.eq.Scalar %arg0, %int1029 : !torch.vtensor<[1,11],si64>, !torch.int -> !torch.vtensor<[1,11],i1>
    %10 = torch.aten.logical_or %8, %9 : !torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11],i1> -> !torch.vtensor<[1,11],i1>
    return %10 : !torch.vtensor<[1,11],i1>
  }
}
