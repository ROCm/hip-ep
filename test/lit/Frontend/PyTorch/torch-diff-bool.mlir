// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @diff(%x: !torch.vtensor<[2,4],i1>) -> !torch.vtensor<[2,3],i1> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[2,4],i1>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @xor(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[2,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.logical_xor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @bitwise_xor(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[2,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.bitwise_xor.Tensor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
  func.func @xor_broadcast(%a: !torch.vtensor<[2,3],i1>, %b: !torch.vtensor<[1,3],i1>) -> !torch.vtensor<[2,3],i1> {
    %out = torch.aten.logical_xor %a, %b : !torch.vtensor<[2,3],i1>, !torch.vtensor<[1,3],i1> -> !torch.vtensor<[2,3],i1>
    return %out : !torch.vtensor<[2,3],i1>
  }
}
