// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @conv_f32(%x: !torch.vtensor<[2,8,8,8],f32>, %w: !torch.vtensor<[8,16,2,2],f32>) -> !torch.vtensor<[2,16,17,17],f32> {
    %true = torch.constant.bool true
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %none = torch.constant.none
    %stride = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %ones = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.convolution %x, %w, %none, %stride, %zeros, %ones, %true, %ones, %one : !torch.vtensor<[2,8,8,8],f32>, !torch.vtensor<[8,16,2,2],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[2,16,17,17],f32>
    return %r : !torch.vtensor<[2,16,17,17],f32>
  }
}
