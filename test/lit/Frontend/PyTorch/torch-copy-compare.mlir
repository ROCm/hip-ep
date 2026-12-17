// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%dst: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[3],f32>, %ints: !torch.vtensor<[3],si64>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[3],i1>) {
    %false = torch.constant.bool false
    %threshold = torch.constant.float 1.500000e+00
    %copy = torch.aten.copy %dst, %src, %false : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    %less = torch.aten.lt.Scalar %ints, %threshold : !torch.vtensor<[3],si64>, !torch.float -> !torch.vtensor<[3],i1>
    return %copy, %less : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],i1>
  }
}
