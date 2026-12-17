// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: positional math.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.arg_max([[CTX]]) ins({{.*}} : tensor<2x3xf32>) outs({{.*}} : tensor<2x1xi64>) {axis = 1 : i64} : tensor<2x1xi64>
// CHECK: hip.gather_elements([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<2x1xi64>) outs({{.*}} : tensor<2x1xf32>) {axis = 1 : i64} : tensor<2x1xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x3xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: hip.cumsum([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<i64>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: hip.cumsum([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xi64>, tensor<i64>) outs({{.*}} : tensor<2x3xi64>) : tensor<2x3xi64>
// CHECK: return {{.*}}, {{.*}}, {{.*}}, {{.*}} : tensor<2xf32>, tensor<2xi64>, tensor<2x3xf32>, tensor<2x3xi64>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @position(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<i64>) outs({{.*}} : tensor<f32>) {to = 1 : i64} : tensor<f32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.mod([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) {fmod = 1 : i64} : tensor<5xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<f32>) outs({{.*}} : tensor<i1>) : tensor<i1>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<i1>, tensor<5xi1>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<5xi1>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<5xi1>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xi1>, tensor<5xi1>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<5xi1>, tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.floor([[CTX]]) ins({{.*}} : tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<5xf32>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) -> tensor<5xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<5xi1>, tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) -> tensor<5xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xi1>) : tensor<5xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<5xi1>, tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<f32>) outs({{.*}} : tensor<i1>) : tensor<i1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<i1>, tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.constant {value = dense<2.99573231> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<f32>) outs({{.*}} : tensor<5xf32>) -> tensor<5xf32>
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x5xi1>, tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<1x5xf32>) : tensor<1x5xf32>
// CHECK: return {{.*}} : tensor<1x5xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%data: !torch.vtensor<[2,3],f32>, %mask: !torch.vtensor<[2,3],i1>, %ids: !torch.vtensor<[2,3],si64>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>) {
    %dim0 = torch.constant.int 0
    %last = torch.constant.int -1
    %f32 = torch.constant.int 6
    %none = torch.constant.none
    %false = torch.constant.bool false
    %values, %indices = torch.aten.max.dim %data, %last, %false : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
    %mask_scan = torch.aten.cumsum %mask, %dim0, %f32 : !torch.vtensor<[2,3],i1>, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>
    %id_scan = torch.aten.cumsum %ids, %last, %none : !torch.vtensor<[2,3],si64>, !torch.int, !torch.none -> !torch.vtensor<[2,3],si64>
    return %values, %indices, %mask_scan, %id_scan : !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>
  }

  func.func @position(%input: !torch.vtensor<[5],f32>, %divisor: !torch.vtensor<[],si64>, %mask: !torch.vtensor<[1,5],i1>) -> !torch.vtensor<[1,5],f32> {
    %floor = torch.constant.str "floor"
    %base = torch.constant.int 20
    %exponent = torch.aten.div.Tensor_mode %input, %divisor, %floor : !torch.vtensor<[5],f32>, !torch.vtensor<[],si64>, !torch.str -> !torch.vtensor<[5],f32>
    %pow = torch.aten.pow.Scalar %base, %exponent : !torch.int, !torch.vtensor<[5],f32> -> !torch.vtensor<[5],f32>
    %selected = torch.aten.where.self %mask, %pow, %input : !torch.vtensor<[1,5],i1>, !torch.vtensor<[5],f32>, !torch.vtensor<[5],f32> -> !torch.vtensor<[1,5],f32>
    return %selected : !torch.vtensor<[1,5],f32>
  }
}
