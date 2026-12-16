// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%half: !torch.vtensor<[1,1,7],f16>, %full: !torch.vtensor<[1,1,7],f32>) -> (!torch.vtensor<[1,1,7],f16>, !torch.vtensor<[1,1,7],f32>) {
    %relu = torch.aten.relu %half : !torch.vtensor<[1,1,7],f16> -> !torch.vtensor<[1,1,7],f16>
    %sigmoid = torch.aten.sigmoid %full : !torch.vtensor<[1,1,7],f32> -> !torch.vtensor<[1,1,7],f32>
    return %relu, %sigmoid : !torch.vtensor<[1,1,7],f16>, !torch.vtensor<[1,1,7],f32>
  }
}
