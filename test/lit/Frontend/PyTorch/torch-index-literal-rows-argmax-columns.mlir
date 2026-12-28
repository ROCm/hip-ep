// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A text encoder pools the hidden state at the end-of-text token:
// hidden[arange(batch), ids.argmax(-1)]. The argmax is below the length of the
// axis it indexes, so the lookup is one gather from the data with its two
// leading axes merged, at columns + row * length.

// CHECK-LABEL: func.func @pooled(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[HIDDEN:%[a-z0-9_]+]]: tensor<1x4x3xf32>
// CHECK: hip.arg_max({{.*}}) ins({{.*}} : tensor<1x4xi64>)
// CHECK: [[NEG:%.+]] = hip.constant {value = dense<0> : tensor<1xi64>} : tensor<1xi64>
// CHECK: [[AT:%.+]] = hip.sub([[CTX]]) ins({{.*}}, [[NEG]] : tensor<1xi64>, tensor<1xi64>) outs({{.*}} : tensor<1xi64>) : tensor<1xi64>
// CHECK: [[FLAT:%.+]] = tensor.collapse_shape [[HIDDEN]] {{.*}} : tensor<1x4x3xf32> into tensor<4x3xf32>
// CHECK: hip.gather([[CTX]]) ins([[FLAT]], [[AT]] : tensor<4x3xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x3xf32>) : tensor<1x3xf32>
// CHECK-NOT: torch.
module {
  func.func @pooled(%hidden: !torch.vtensor<[1,4,3],f32>, %ids: !torch.vtensor<[1,4],si64>) -> !torch.vtensor<[1,3],f32> {
    %minus_one = torch.constant.int -1
    %false = torch.constant.bool false
    %rows = torch.vtensor.literal(dense<0> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %values, %columns = torch.aten.max.dim %ids, %minus_one, %false : !torch.vtensor<[1,4],si64>, !torch.int, !torch.bool -> !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>
    %indices = torch.prim.ListConstruct %rows, %columns : (!torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %hidden, %indices : !torch.vtensor<[1,4,3],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,3],f32>
    return %r : !torch.vtensor<[1,3],f32>
  }
}
