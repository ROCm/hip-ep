// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A model's constants are stored as resources, not inline. A channel permutation
// stored that way is an index literal like any other: one literal per axis,
// broadcast to the result, lowers to one gather from the flattened data.

// CHECK-LABEL: func.func @permute_channels(
// CHECK: tensor.collapse_shape {{.*}} : tensor<1x3x1x1xf32> into tensor<3xf32>
// CHECK: hip.constant {value = dense<{{.*}}2{{.*}}0{{.*}}1{{.*}}> : tensor<1x3x1x1xi64>} : tensor<1x3x1x1xi64>
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<3xf32>, tensor<1x3x1x1xi64>) outs({{.*}} : tensor<1x3x1x1xf32>)
// CHECK-NOT: torch.
module {
  func.func @permute_channels(%x: !torch.vtensor<[1,3,1,1],f32>) -> !torch.vtensor<[1,3,1,1],f32> {
    %zeros = torch.vtensor.literal(dense<0> : tensor<1x3x1x1xsi64>) : !torch.vtensor<[1,3,1,1],si64>
    %channels = torch.vtensor.literal(dense_resource<torch_permutation> : tensor<1x3x1x1xsi64>) : !torch.vtensor<[1,3,1,1],si64>
    %indices = torch.prim.ListConstruct %zeros, %channels, %zeros, %zeros : (!torch.vtensor<[1,3,1,1],si64>, !torch.vtensor<[1,3,1,1],si64>, !torch.vtensor<[1,3,1,1],si64>, !torch.vtensor<[1,3,1,1],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,3,1,1],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,3,1,1],f32>
    return %r : !torch.vtensor<[1,3,1,1],f32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_permutation: "0x08000000020000000000000000000000000000000100000000000000"
    }
  }
#-}
