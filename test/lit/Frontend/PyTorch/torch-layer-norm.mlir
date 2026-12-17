// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%input: !torch.vtensor<[2,3,4],f16>, %weight: !torch.vtensor<[3,4],f16>, %bias: !torch.vtensor<[3,4],f16>) -> (!torch.vtensor<[2,3,4],f16>, !torch.vtensor<[2,3,4],f16>) {
    %three = torch.constant.int 3
    %four = torch.constant.int 4
    %shape = torch.prim.ListConstruct %three, %four : (!torch.int, !torch.int) -> !torch.list<int>
    %eps = torch.constant.float 1.000000e-05
    %true = torch.constant.bool true
    %none = torch.constant.none
    %layer = torch.aten.layer_norm %input, %shape, %weight, %bias, %eps, %true : !torch.vtensor<[2,3,4],f16>, !torch.list<int>, !torch.vtensor<[3,4],f16>, !torch.vtensor<[3,4],f16>, !torch.float, !torch.bool -> !torch.vtensor<[2,3,4],f16>
    %native, %mean, %rstd = torch.aten.native_layer_norm %input, %shape, %weight, %none, %eps : !torch.vtensor<[2,3,4],f16>, !torch.list<int>, !torch.vtensor<[3,4],f16>, !torch.none, !torch.float -> !torch.vtensor<[2,3,4],f16>, !torch.vtensor<[2,1,1],f16>, !torch.vtensor<[2,1,1],f16>
    return %layer, %native : !torch.vtensor<[2,3,4],f16>, !torch.vtensor<[2,3,4],f16>
  }
}
