// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%left: !torch.vtensor<[2],f32>, %right: !torch.vtensor<[3],f32>, %counts: !torch.vtensor<[3],si64>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[3],si64>) {
    %one = torch.constant.int 1
    %three = torch.constant.int 3
    %twoPointFive = torch.constant.float 2.5
    %power = torch.vtensor.literal(dense<3.0> : tensor<1x3xf32>) : !torch.vtensor<[1,3],f32>
    %shifted = torch.aten.rsub.Scalar %left, %three, %one : !torch.vtensor<[2],f32>, !torch.int, !torch.int -> !torch.vtensor<[2],f32>
    %raised = torch.aten.pow.Tensor_Scalar %right, %twoPointFive : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
    %product = torch.aten.outer %shifted, %raised : !torch.vtensor<[2],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
    %powered = torch.aten.pow.Tensor_Tensor %product, %power : !torch.vtensor<[2,3],f32>, !torch.vtensor<[1,3],f32> -> !torch.vtensor<[2,3],f32>
    %remainder = torch.aten.remainder.Scalar %counts, %three : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3],si64>
    return %powered, %remainder : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],si64>
  }
}
