// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: constant range comparison.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<8.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.range([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<f32>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<4xf32>) : tensor<4xf32>
// CHECK: hip.constant {value = dense<7> : tensor<i64>} : tensor<i64>
// CHECK: hip.constant {value = dense<-1> : tensor<i64>} : tensor<i64>
// CHECK: hip.constant {value = dense<-2> : tensor<i64>} : tensor<i64>
// CHECK: hip.range([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<i64>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<4xi64>) : tensor<4xi64>
// CHECK: hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x4xi1>) : tensor<1x4xi1>
// CHECK: hip.constant {value = dense<0.999989986> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xi1>) : tensor<1x4xi1>
// CHECK: hip.constant {value = dense<-1> : tensor<i64>} : tensor<i64>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<4xi64>, tensor<i64>) outs({{.*}} : tensor<4xi1>) : tensor<4xi1>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xi1>) : tensor<1x4xi1>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xi1>) : tensor<1x4xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xi1>, tensor<1x4xi1>) outs({{.*}} : tensor<1x4xi1>) : tensor<1x4xi1>
// CHECK: return {{.*}}, {{.*}}, {{.*}}, {{.*}}, {{.*}}, {{.*}} : tensor<4xf32>, tensor<4xi64>, tensor<1x4xi1>, tensor<1x4xi1>, tensor<4xi1>, tensor<1x4xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%boxes: !torch.vtensor<[1,4],f32>, %ids: !torch.vtensor<[4],si64>) -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,4],i1>, !torch.vtensor<[1,4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[1,4],i1>) {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %layout = torch.constant.int 0
    %f32 = torch.constant.int 6
    %two = torch.constant.int 2
    %seven = torch.constant.int 7
    %eight = torch.constant.int 8
    %minusOne = torch.constant.int -1
    %minusTwo = torch.constant.int -2
    %lo = torch.constant.float 1.000000e-05
    %hi = torch.constant.float 9.999900e-01
    %range = torch.aten.arange.start_step %layout, %eight, %two, %f32, %layout, %device, %false : !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[4],f32>
    %descending = torch.aten.arange.start_step %seven, %minusOne, %minusTwo, %none, %none, %device, %none : !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.Device, !torch.none -> !torch.vtensor<[4],si64>
    %below = torch.aten.lt.Scalar %boxes, %lo : !torch.vtensor<[1,4],f32>, !torch.float -> !torch.vtensor<[1,4],i1>
    %above = torch.aten.gt.Scalar %boxes, %hi : !torch.vtensor<[1,4],f32>, !torch.float -> !torch.vtensor<[1,4],i1>
    %negative = torch.aten.lt.Scalar %ids, %minusOne : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],i1>
    %nonnegative = torch.aten.ge.Scalar %boxes, %layout : !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[1,4],i1>
    return %range, %descending, %below, %above, %negative, %nonnegative : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,4],i1>, !torch.vtensor<[1,4],i1>, !torch.vtensor<[4],i1>, !torch.vtensor<[1,4],i1>
  }
}
