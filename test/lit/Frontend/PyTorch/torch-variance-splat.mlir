// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The variance of a finite splat constant is exactly zero and its mean is the
// splat value, so both fold to constants of the reduced shape.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>)
// CHECK: [[VAR:%.*]] = hip.constant {value = dense<0.000000e+00> : tensor<2xf32>} : tensor<2xf32>
// CHECK: [[VAR2:%.*]] = hip.constant {value = dense<0.000000e+00> : tensor<2xf32>} : tensor<2xf32>
// CHECK: [[MEAN:%.*]] = hip.constant {value = dense<3.000000e+00> : tensor<2xf32>} : tensor<2xf32>
// CHECK: return [[VAR]], [[VAR2]], [[MEAN]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
// CHECK-NOT: torch.

module {
  func.func @main() -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>) {
    %input = torch.vtensor.literal(dense<3.000000e+00> : tensor<2x4xf32>) : !torch.vtensor<[2,4],f32>
    %axis = torch.constant.int 1
    %axes = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %correction = torch.constant.int 1
    %keep = torch.constant.bool false
    %var = torch.aten.var.correction %input, %axes, %correction, %keep : !torch.vtensor<[2,4],f32>, !torch.list<int>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>
    %var2, %mean = torch.aten.var_mean.correction %input, %axes, %correction, %keep : !torch.vtensor<[2,4],f32>, !torch.list<int>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
    return %var, %var2, %mean : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
}
