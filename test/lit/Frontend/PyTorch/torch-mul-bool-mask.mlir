// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A floating-point tensor multiplied by a Boolean mask promotes the mask to
// the floating-point type.
// CHECK-LABEL: func.func @mul_bool_mask
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<4x2xf32>, %[[M:.*]]: tensor<4x2xi1>
// CHECK: %[[F:.*]] = hip.cast(%[[CTX]]) ins(%[[M]] : tensor<4x2xi1>) outs({{.*}} : tensor<4x2xf32>)
// CHECK: hip.mul(%[[CTX]]) ins(%[[X]], %[[F]] : tensor<4x2xf32>, tensor<4x2xf32>)
// CHECK-NOT: torch.
module {
  func.func @mul_bool_mask(%x: !torch.vtensor<[4,2],f32>, %m: !torch.vtensor<[4,2],i1>) -> !torch.vtensor<[4,2],f32> {
    %r = torch.aten.mul.Tensor %x, %m : !torch.vtensor<[4,2],f32>, !torch.vtensor<[4,2],i1> -> !torch.vtensor<[4,2],f32>
    return %r : !torch.vtensor<[4,2],f32>
  }
}
