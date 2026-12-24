// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An INT64 add lowers directly to hip.add.

// CHECK-LABEL: func.func @add_tensors(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<49x49xi64>, [[Y:%[a-z0-9_]+]]: tensor<49x49xi64>
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.sub
// CHECK: hip.add([[CTX]]) ins([[X]], [[Y]] : tensor<49x49xi64>, tensor<49x49xi64>) outs({{.*}} : tensor<49x49xi64>) -> tensor<49x49xi64>
// CHECK-NOT: torch.
module {
  func.func @add_tensors(%x: !torch.vtensor<[49,49],si64>, %y: !torch.vtensor<[49,49],si64>) -> !torch.vtensor<[49,49],si64> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %x, %y, %one : !torch.vtensor<[49,49],si64>, !torch.vtensor<[49,49],si64>, !torch.int -> !torch.vtensor<[49,49],si64>
    return %r : !torch.vtensor<[49,49],si64>
  }
}
