// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%input: !torch.vtensor<[1,1,2,3],bf16>) -> !torch.vtensor<[1,1,4,6],bf16> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %nearest = torch.constant.str "nearest"
    %two = torch.constant.float 2.000000e+00
    %scales = torch.prim.ListConstruct %two, %two : (!torch.float, !torch.float) -> !torch.list<float>
    %resized = torch.aten.__interpolate.size_list_scale_list %input, %none, %scales, %nearest, %none, %none, %false : !torch.vtensor<[1,1,2,3],bf16>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,4,6],bf16>
    return %resized : !torch.vtensor<[1,1,4,6],bf16>
  }
}
