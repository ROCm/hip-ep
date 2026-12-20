// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// `--hip-resolve-if-result-dims` reads a Reshape target held by a file-backed
// `hip.constant`: an external initializer keeps its file range rather than an
// inline `value`, and is still a constant shape, not a data-dependent one.

// RUN: split-file %s %t
// The i64 shape [6, 8, 64], little-endian.
// RUN: printf '\006\000\000\000\000\000\000\000\010\000\000\000\000\000\000\000\100\000\000\000\000\000\000\000' > %t/shape.bin
// RUN: cd %t && hip-mlir-opt file-shape.mlir --hip-resolve-if-result-dims --cse | FileCheck %s
// A bool Where mask [false, true, true], one byte per element as external
// bool data is stored.
// RUN: printf '\000\001\001' > %t/mask.bin
// RUN: cd %t && hip-mlir-opt file-mask.mlir --hip-resolve-if-result-dims --canonicalize | FileCheck %s --check-prefix=MASK
// A file-backed table of 5000 i64 elements is not read as shape data, even
// when only a 3-element slice of it is the Reshape target.
// RUN: %python %t/gen_table.py %t/table.bin
// RUN: cd %t && not hip-mlir-opt file-table.mlir --hip-resolve-if-result-dims 2>&1 | FileCheck %s --check-prefix=TABLE
// The first 8 elements of the same file, as their own carrier, are read.
// RUN: cd %t && hip-mlir-opt file-small-table.mlir --hip-resolve-if-result-dims --canonicalize | FileCheck %s --check-prefix=SMALL

// CHECK-LABEL: func.func @file_shape(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %{{.*}}: tensor<?x?xf32>)
// CHECK-DAG: %[[C6:.*]] = arith.constant 6 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[C6]], %[[C4]] : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

// Element 0 of where(mask, dims, [6, 8, 64]) is the fallback 6: the mask byte
// is read as one bool, not as packed bits.
// MASK-LABEL: func.func @file_mask(
// MASK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %{{.*}}: tensor<?x?xf32>)
// MASK-DAG: %[[C6:.*]] = arith.constant 6 : index
// MASK-DAG: %[[C4:.*]] = arith.constant 4 : index
// MASK: %[[SIZE:.*]] = arith.select %[[COND]], %[[C6]], %[[C4]] : index
// MASK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// MASK-NOT: hip.if_result_dim

// TABLE: dim 0 of If output 0 is not host shape arithmetic on the If inputs in table_then

// SMALL-LABEL: func.func @file_small_table(
// SMALL-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %{{.*}}: tensor<?x?xf32>)
// SMALL-DAG: %[[C6:.*]] = arith.constant 6 : index
// SMALL-DAG: %[[C4:.*]] = arith.constant 4 : index
// SMALL: %[[SIZE:.*]] = arith.select %[[COND]], %[[C6]], %[[C4]] : index
// SMALL: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

//--- file-shape.mlir
module {
  func.func @file_shape(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @file_then else @file_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @file_then else @file_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @file_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = hip.constant {location = "shape.bin", offset = 0 : i64,
                           size = 24 : i64} : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @file_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

//--- file-mask.mlir
module {
  func.func @file_mask(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @mask_then else @mask_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @mask_then else @mask_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @mask_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %mask = hip.constant {location = "mask.bin", offset = 0 : i64,
                          size = 3 : i64} : tensor<3xi1>
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %dims = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %fallback = arith.constant dense<[6, 8, 64]> : tensor<3xi64>
    %w_init = tensor.empty() : tensor<3xi64>
    %w = hip.where(%ctx) ins(%mask, %dims, %fallback
        : tensor<3xi1>, tensor<3xi64>, tensor<3xi64>)
        outs(%w_init : tensor<3xi64>) : tensor<3xi64>
    %y = tensor.reshape %x(%w)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @mask_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

//--- gen_table.py
import sys

with open(sys.argv[1], "wb") as f:
    f.write((6).to_bytes(8, "little") * 5000)

//--- file-table.mlir
module {
  func.func @file_table(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @table_then else @table_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @table_then else @table_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @table_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %table = hip.constant {location = "table.bin", offset = 0 : i64,
                           size = 40000 : i64} : tensor<5000xi64>
    %shape = tensor.extract_slice %table[0] [3] [1]
        : tensor<5000xi64> to tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @table_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}
//--- file-small-table.mlir
module {
  func.func @file_small_table(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @small_then else @small_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @small_then else @small_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @small_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %table = hip.constant {location = "table.bin", offset = 0 : i64,
                           size = 64 : i64} : tensor<8xi64>
    %shape = tensor.extract_slice %table[0] [3] [1]
        : tensor<8xi64> to tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @small_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}
