// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// One literal index tensor per axis, broadcast against each other, selects
// single elements. The flat source positions are known at compile time, so the
// lookup is one gather from the flattened data: the shape of a causal-mask
// lookup mask[batch, position] with INT64 data.

// CHECK-LABEL: func.func @mask_lookup(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[DATA:%[a-z0-9_]+]]: tensor<1x4xi64>
// CHECK: [[FLAT:%.+]] = tensor.collapse_shape [[DATA]] {{.*}} : tensor<1x4xi64> into tensor<4xi64>
// CHECK: [[AT:%.+]] = hip.constant {{.*}} : tensor<1x1x4x1xi64>
// CHECK: hip.gather([[CTX]]) ins([[FLAT]], [[AT]] : tensor<4xi64>, tensor<1x1x4x1xi64>) outs({{.*}} : tensor<1x1x4x1xi64>) : tensor<1x1x4x1xi64>
// CHECK-NOT: torch.
module {
  func.func @mask_lookup(%data: !torch.vtensor<[1,4],si64>) -> !torch.vtensor<[1,1,4,1],si64> {
    %batch = torch.vtensor.literal(dense<0> : tensor<1x1x1x1xsi64>) : !torch.vtensor<[1,1,1,1],si64>
    %position = torch.vtensor.literal(dense<[[[[0], [1], [2], [3]]]]> : tensor<1x1x4x1xsi64>) : !torch.vtensor<[1,1,4,1],si64>
    %indices = torch.prim.ListConstruct %batch, %position : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,4,1],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %data, %indices : !torch.vtensor<[1,4],si64>, !torch.list<vtensor> -> !torch.vtensor<[1,1,4,1],si64>
    return %r : !torch.vtensor<[1,1,4,1],si64>
  }
}

// -----

// A negative index counts from the end of its axis.

// CHECK-LABEL: func.func @negative_index(
// CHECK: hip.constant {value = dense<{{.*}}7, 0{{.*}}> : tensor<1x2xi64>} : tensor<1x2xi64>
// CHECK: hip.gather({{.*}}) ins({{.*}} : tensor<8xf32>, tensor<1x2xi64>) outs({{.*}} : tensor<1x2xf32>)
// CHECK-NOT: torch.
module {
  func.func @negative_index(%data: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[1,2],f32> {
    %row = torch.vtensor.literal(dense<[[-1, 0]]> : tensor<1x2xsi64>) : !torch.vtensor<[1,2],si64>
    %col = torch.vtensor.literal(dense<[[-1, 0]]> : tensor<1x2xsi64>) : !torch.vtensor<[1,2],si64>
    %indices = torch.prim.ListConstruct %row, %col : (!torch.vtensor<[1,2],si64>, !torch.vtensor<[1,2],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %data, %indices : !torch.vtensor<[2,4],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    return %r : !torch.vtensor<[1,2],f32>
  }
}
