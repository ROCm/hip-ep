// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Four indices with depth 2^62 + 1 have an element count of 2^64 + 4, which
// wraps to 4 in 64-bit arithmetic. The depth is rejected before the count is
// computed, so the oversized constant is never materialized.

module {
  func.func @main() -> !torch.vtensor<[4,4611686018427387905],si64> {
    %depth = torch.constant.int 4611686018427387905
    %index = torch.vtensor.literal(dense<[0, 0, 0, 0]> : tensor<4xsi64>) : !torch.vtensor<[4],si64>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.one_hot'}}
    %result = torch.aten.one_hot %index, %depth : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4,4611686018427387905],si64>
    return %result : !torch.vtensor<[4,4611686018427387905],si64>
  }
}
