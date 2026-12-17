// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @rank3(%a: !torch.vtensor<[8,3,5],f32>) -> !torch.vtensor<[2,6,10],f32> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[8,3,5],f32>, !torch.int -> !torch.vtensor<[2,6,10],f32>
    return %o : !torch.vtensor<[2,6,10],f32>
  }
  func.func @main(%a: !torch.vtensor<[1,8,3,5],f16>) -> !torch.vtensor<[1,2,6,10],f16> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,8,3,5],f16>, !torch.int -> !torch.vtensor<[1,2,6,10],f16>
    return %o : !torch.vtensor<[1,2,6,10],f16>
  }
  func.func @lead2(%a: !torch.vtensor<[2,1,8,3,5],f32>) -> !torch.vtensor<[2,1,2,6,10],f32> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[2,1,8,3,5],f32>, !torch.int -> !torch.vtensor<[2,1,2,6,10],f32>
    return %o : !torch.vtensor<[2,1,2,6,10],f32>
  }
  func.func @channels12(%a: !torch.vtensor<[1,12,3,5],f32>) -> !torch.vtensor<[1,3,6,10],f32> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,12,3,5],f32>, !torch.int -> !torch.vtensor<[1,3,6,10],f32>
    return %o : !torch.vtensor<[1,3,6,10],f32>
  }
}
