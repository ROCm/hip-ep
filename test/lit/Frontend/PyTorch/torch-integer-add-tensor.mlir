// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// INT64 has multiplication and subtraction kernels but no addition one, so
// x + y lowers to x - (y * -1): the same integer result.

// CHECK-LABEL: func.func @add_tensors(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<49x49xi64>, [[Y:%[a-z0-9_]+]]: tensor<49x49xi64>
// CHECK: [[M1:%.+]] = hip.constant {value = dense<-1> : tensor<i64>} : tensor<i64>
// CHECK: [[NEG:%.+]] = hip.mul([[CTX]]) ins([[Y]], [[M1]] : tensor<49x49xi64>, tensor<i64>) outs({{.*}} : tensor<49x49xi64>) -> tensor<49x49xi64>
// CHECK: hip.sub([[CTX]]) ins([[X]], [[NEG]] : tensor<49x49xi64>, tensor<49x49xi64>) outs({{.*}} : tensor<49x49xi64>) : tensor<49x49xi64>
// CHECK-NOT: hip.add
// CHECK-NOT: torch.
module {
  func.func @add_tensors(%x: !torch.vtensor<[49,49],si64>, %y: !torch.vtensor<[49,49],si64>) -> !torch.vtensor<[49,49],si64> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %x, %y, %one : !torch.vtensor<[49,49],si64>, !torch.vtensor<[49,49],si64>, !torch.int -> !torch.vtensor<[49,49],si64>
    return %r : !torch.vtensor<[49,49],si64>
  }
}
