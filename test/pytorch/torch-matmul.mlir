// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%lhs: !torch.vtensor<[11,8],f16>, %rhs: !torch.vtensor<[8,2],f16>,
                  %batchLhs: !torch.vtensor<[2,3,4],f16>,
                  %batchRhs: !torch.vtensor<[2,4,5],f16>)
      -> (!torch.vtensor<[11,2],f16>, !torch.vtensor<[2,3,5],f16>) {
    %mm = torch.aten.mm %lhs, %rhs : !torch.vtensor<[11,8],f16>, !torch.vtensor<[8,2],f16> -> !torch.vtensor<[11,2],f16>
    %bmm = torch.aten.bmm %batchLhs, %batchRhs : !torch.vtensor<[2,3,4],f16>, !torch.vtensor<[2,4,5],f16> -> !torch.vtensor<[2,3,5],f16>
    return %mm, %bmm : !torch.vtensor<[11,2],f16>, !torch.vtensor<[2,3,5],f16>
  }
}
