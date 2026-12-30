// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A padding mask is Boolean, and the gather moves bytes, so a lookup into it
// lowers like one into any other data.

// CHECK-LABEL: func.func @mask_lookup(
// CHECK: tensor.collapse_shape {{.*}} : tensor<1x4xi1> into tensor<4xi1>
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<4xi1>, tensor<1x1x1x4xi64>) outs({{.*}} : tensor<1x1x1x4xi1>)
// CHECK-NOT: torch.
module {
  func.func @mask_lookup(%mask: !torch.vtensor<[1,4],i1>) -> !torch.vtensor<[1,1,1,4],i1> {
    %batch = torch.vtensor.literal(dense<0> : tensor<1x1x1x1xsi64>) : !torch.vtensor<[1,1,1,1],si64>
    %position = torch.vtensor.literal(dense<[[[[0, 1, 2, 3]]]]> : tensor<1x1x1x4xsi64>) : !torch.vtensor<[1,1,1,4],si64>
    %indices = torch.prim.ListConstruct %batch, %position : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,1,4],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %mask, %indices : !torch.vtensor<[1,4],i1>, !torch.list<vtensor> -> !torch.vtensor<[1,1,1,4],i1>
    return %r : !torch.vtensor<[1,1,1,4],i1>
  }
}
