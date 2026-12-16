// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%input: !torch.vtensor<[1,11,768],f32>, %bias: !torch.vtensor<[768],f32>) -> !torch.vtensor<[1,11,768],f32> {
    %one = torch.constant.int 1
    %0 = torch.aten.add.Tensor %input, %bias, %one : !torch.vtensor<[1,11,768],f32>, !torch.vtensor<[768],f32>, !torch.int -> !torch.vtensor<[1,11,768],f32>
    return %0 : !torch.vtensor<[1,11,768],f32>
  }
}
