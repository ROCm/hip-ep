// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @identity(%a: !torch.vtensor<[1,4,3,5],f32>) -> !torch.vtensor<[1,4,3,5],f32> {
    %r = torch.constant.int 1
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,4,3,5],f32>, !torch.int -> !torch.vtensor<[1,4,3,5],f32>
    return %o : !torch.vtensor<[1,4,3,5],f32>
  }
}
