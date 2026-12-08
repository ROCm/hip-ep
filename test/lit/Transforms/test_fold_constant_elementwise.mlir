// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-fold-constant-elementwise replaces a float hip.add / sub / mul /
// div of two constants with one inline constant, rounded like the runtime
// kernels, and leaves every op it cannot or must not fold.
//
// Test cases:
// 1. norm_weight_plus_one - f16 [4] + scalar 1.0 (the zero-centred RMSNorm
//                           weight an export stores as w and applies as w + 1)
// 2. broadcast_2d         - [2,1] * [3] broadcasts to [2,3]
// 3. sub_div_chain        - (a - b) / c folds through both ops
// 4. f16_rounding         - the sum rounds to nearest-even in f16
// 5. file_backed          - a file-backed operand is read from its byte range
// 6. non_constant         - one operand is a function argument, op survives
// 7. memory_operand       - a memory-address operand is never read, op survives
// 8. integer              - integer ops are left alone
// ============================================================================

// RUN: split-file %s %t
// The four f16 values 0.5, -0.25, 2.0, 0.0, little-endian.
// RUN: printf '\000\070\000\264\000\100\000\000' > %t/weights.bin
// RUN: hip-mlir-opt %t/main.mlir --hip-fold-constant-elementwise --canonicalize | FileCheck %s
// RUN: cd %t && hip-mlir-opt file-source.mlir --hip-fold-constant-elementwise --canonicalize | FileCheck %s --check-prefix=FILE

//--- main.mlir
module {
  // --------------------------------------------------------------------------
  // 1. w + 1 with a scalar constant.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @norm_weight_plus_one
  // CHECK-NOT:     hip.add
  // CHECK:         %[[C:.*]] = hip.constant {value = dense<[1.500000e+00, 7.500000e-01, 3.000000e+00, 1.000000e+00]> : tensor<4xf16>} : tensor<4xf16>
  // CHECK:         return %[[C]]
  func.func @norm_weight_plus_one(%ctx: !hip.context) -> tensor<4xf16> {
    %w = hip.constant {value = dense<[0.5, -0.25, 2.0, 0.0]> : tensor<4xf16>} : tensor<4xf16>
    %one = hip.constant {value = dense<1.0> : tensor<f16>} : tensor<f16>
    %e = tensor.empty() : tensor<4xf16>
    %y = hip.add(%ctx) ins(%w, %one : tensor<4xf16>, tensor<f16>)
        outs(%e : tensor<4xf16>) -> tensor<4xf16>
    return %y : tensor<4xf16>
  }

  // --------------------------------------------------------------------------
  // 2. Numpy broadcasting of both operands.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @broadcast_2d
  // CHECK-NOT:     hip.mul
  // CHECK:         hip.constant {value = dense<{{\[}}[1.000000e+00, 2.000000e+00, 3.000000e+00], [1.000000e+01, 2.000000e+01, 3.000000e+01]]> : tensor<2x3xf32>}
  func.func @broadcast_2d(%ctx: !hip.context) -> tensor<2x3xf32> {
    %a = hip.constant {value = dense<[[1.0], [10.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %b = hip.constant {value = dense<[1.0, 2.0, 3.0]> : tensor<3xf32>} : tensor<3xf32>
    %e = tensor.empty() : tensor<2x3xf32>
    %y = hip.mul(%ctx) ins(%a, %b : tensor<2x1xf32>, tensor<3xf32>)
        outs(%e : tensor<2x3xf32>) -> tensor<2x3xf32>
    return %y : tensor<2x3xf32>
  }

  // --------------------------------------------------------------------------
  // 3. A chain folds op by op.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @sub_div_chain
  // CHECK-NOT:     hip.sub
  // CHECK-NOT:     hip.div
  // CHECK:         hip.constant {value = dense<[1.000000e+00, 2.500000e-01]> : tensor<2xf32>}
  func.func @sub_div_chain(%ctx: !hip.context) -> tensor<2xf32> {
    %a = hip.constant {value = dense<[5.0, 3.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %c = hip.constant {value = dense<[4.0, 4.0]> : tensor<2xf32>} : tensor<2xf32>
    %e0 = tensor.empty() : tensor<2xf32>
    %d = hip.sub(%ctx) ins(%a, %b : tensor<2xf32>, tensor<2xf32>)
        outs(%e0 : tensor<2xf32>) : tensor<2xf32>
    %e1 = tensor.empty() : tensor<2xf32>
    %y = hip.div(%ctx) ins(%d, %c : tensor<2xf32>, tensor<2xf32>)
        outs(%e1 : tensor<2xf32>) : tensor<2xf32>
    return %y : tensor<2xf32>
  }

  // --------------------------------------------------------------------------
  // 4. 2048 + 1 is a tie between 2048 and 2050 in f16 and rounds to even.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @f16_rounding
  // CHECK:         hip.constant {value = dense<2.048000e+03> : tensor<1xf16>}
  func.func @f16_rounding(%ctx: !hip.context) -> tensor<1xf16> {
    %a = hip.constant {value = dense<2048.0> : tensor<1xf16>} : tensor<1xf16>
    %b = hip.constant {value = dense<1.0> : tensor<1xf16>} : tensor<1xf16>
    %e = tensor.empty() : tensor<1xf16>
    %y = hip.add(%ctx) ins(%a, %b : tensor<1xf16>, tensor<1xf16>)
        outs(%e : tensor<1xf16>) -> tensor<1xf16>
    return %y : tensor<1xf16>
  }

  // --------------------------------------------------------------------------
  // 6. A runtime operand: nothing to fold.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @non_constant
  // CHECK:         hip.add
  func.func @non_constant(%ctx: !hip.context, %x: tensor<4xf16>) -> tensor<4xf16> {
    %one = hip.constant {value = dense<1.0> : tensor<f16>} : tensor<f16>
    %e = tensor.empty() : tensor<4xf16>
    %y = hip.add(%ctx) ins(%x, %one : tensor<4xf16>, tensor<f16>)
        outs(%e : tensor<4xf16>) -> tensor<4xf16>
    return %y : tensor<4xf16>
  }

  // --------------------------------------------------------------------------
  // 7. Memory-address carriers are never dereferenced here.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @memory_operand
  // CHECK:         hip.constant {memory_address = 4096 : i64
  // CHECK:         hip.add
  func.func @memory_operand(%ctx: !hip.context) -> tensor<4xf16> {
    %w = hip.constant {memory_address = 4096 : i64, size = 8 : i64} : tensor<4xf16>
    %one = hip.constant {value = dense<1.0> : tensor<f16>} : tensor<f16>
    %e = tensor.empty() : tensor<4xf16>
    %y = hip.add(%ctx) ins(%w, %one : tensor<4xf16>, tensor<f16>)
        outs(%e : tensor<4xf16>) -> tensor<4xf16>
    return %y : tensor<4xf16>
  }

  // --------------------------------------------------------------------------
  // 8. Integer arithmetic is out of scope.
  // --------------------------------------------------------------------------
  // CHECK-LABEL: func.func @integer
  // CHECK:         hip.add
  func.func @integer(%ctx: !hip.context) -> tensor<2xi64> {
    %a = hip.constant {value = dense<[1, 2]> : tensor<2xi64>} : tensor<2xi64>
    %b = hip.constant {value = dense<[3, 4]> : tensor<2xi64>} : tensor<2xi64>
    %e = tensor.empty() : tensor<2xi64>
    %y = hip.add(%ctx) ins(%a, %b : tensor<2xi64>, tensor<2xi64>)
        outs(%e : tensor<2xi64>) -> tensor<2xi64>
    return %y : tensor<2xi64>
  }
}

// --------------------------------------------------------------------------
// 5. File-backed operand: the norm weight arrives as a byte range of the
//    model's external data file, which RUN writes as weights.bin.
// --------------------------------------------------------------------------
// FILE-LABEL: func.func @file_backed
// FILE-NOT:     hip.add
// FILE:         hip.constant {value = dense<[1.500000e+00, 7.500000e-01, 3.000000e+00, 1.000000e+00]> : tensor<4xf16>}

//--- file-source.mlir
module {
  func.func @file_backed(%ctx: !hip.context) -> tensor<4xf16> {
    %w = hip.constant {location = "weights.bin", offset = 0 : i64,
                       size = 8 : i64} : tensor<4xf16>
    %one = hip.constant {value = dense<1.0> : tensor<f16>} : tensor<f16>
    %e = tensor.empty() : tensor<4xf16>
    %y = hip.add(%ctx) ins(%w, %one : tensor<4xf16>, tensor<f16>)
        outs(%e : tensor<4xf16>) -> tensor<4xf16>
    return %y : tensor<4xf16>
  }
}
