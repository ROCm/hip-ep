// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%a: !torch.vtensor<[2,2],f32>) -> (!torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>, !torch.vtensor<[],si64>) {
    %two = torch.constant.int 2
    %zero = torch.constant.int 0
    %float = torch.constant.int 6
    %long = torch.constant.int 4
    %none = torch.constant.none
    %false = torch.constant.bool false
    %truthy = torch.constant.int 1
    %device = torch.constant.device "cuda:0"
    %message = torch.constant.str "test"
    %p = torch.constant.float 0.125
    "torch.aten._assert_scalar"(%truthy, %message) : (!torch.int, !torch.str) -> ()
    %shape = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    "torch.aten._assert_tensor_metadata"(%a, %shape, %none, %float, %none, %none) : (!torch.vtensor<[2,2],f32>, !torch.list<int>, !torch.none, !torch.int, !torch.none, !torch.none) -> ()
    %alias = torch.aten.alias %a : !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,2],f32>
    %clone = torch.aten.clone %alias, %zero : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
    %dropout = torch.aten.dropout %clone, %p, %false : !torch.vtensor<[2,2],f32>, !torch.float, !torch.bool -> !torch.vtensor<[2,2],f32>
    %contiguous = torch.aten.contiguous %dropout, %zero : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
    %full = torch.aten.full_like %contiguous, %two, %float, %none, %none, %false, %none : !torch.vtensor<[2,2],f32>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[2,2],f32>
    %eye = torch.aten.eye %two, %float, %none, %device, %false : !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,2],f32>
    %scalar = torch.aten.scalar_tensor %two, %long, %none, %device, %false : !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],si64>
    return %full, %eye, %scalar : !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>, !torch.vtensor<[],si64>
  }
}
