// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: port stable math.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.log([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.neg([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.log([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<0.693147182> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.neg([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.log([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.neg([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.log([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<2.000000e+01> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.abs([[CTX]]) ins({{.*}} : tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) -> tensor<8xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<f32>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.and([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: hip.or([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xi1>, tensor<8xi1>) outs({{.*}} : tensor<8xi1>) : tensor<8xi1>
// CHECK: return {{.*}}, {{.*}} : tensor<8xf32>, tensor<8xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[8],f32>, %y: !torch.vtensor<[8],f32>) -> (!torch.vtensor<[8],f32>, !torch.vtensor<[8],i1>) {
    %zero = torch.constant.float 0.00001
    %one = torch.constant.float 1.0
    %twenty = torch.constant.float 20.0
    %true = torch.constant.bool true
    %log = torch.aten.log1p %x : !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %sum = torch.aten.logaddexp %log, %y : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %sum2 = torch.aten.logaddexp2 %log, %y : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %softplus = torch.aten.softplus %sum, %one, %twenty : !torch.vtensor<[8],f32>, !torch.float, !torch.float -> !torch.vtensor<[8],f32>
    %comparison = torch.aten.isclose %softplus, %sum2, %zero, %zero, %true : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32>, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[8],i1>
    return %softplus, %comparison : !torch.vtensor<[8],f32>, !torch.vtensor<[8],i1>
  }
}
