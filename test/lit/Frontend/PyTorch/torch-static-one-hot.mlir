// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main() -> !torch.vtensor<[2,3],si64> {
    %depth = torch.constant.int -1
    %index = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %result = torch.aten.one_hot %index, %depth : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %result : !torch.vtensor<[2,3],si64>
  }
}
