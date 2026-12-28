// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// hip-generate-interface builds the pool offset table from buffer_count
// entries of buffer_offsets. A summary whose count and offsets disagree must
// fail with an error instead of reading past the end of the array,
// and so must an offset that is not an integer.

// RUN: not hip-mlir-opt --hip-to-llvm-pipeline --split-input-file %s 2>&1 | FileCheck %s

// CHECK: error: pool summary disagrees with itself: hipdnn.buffer_count is 2 but hipdnn.buffer_offsets has length 1

module attributes {
  hipdnn.input_count = 1 : i64,
  hipdnn.input_shapes = [array<i64: 8>],
  hipdnn.input_element_sizes = array<i64: 4>,
  hipdnn.output_count = 1 : i64,
  hipdnn.output_shapes = [array<i64: 8>],
  hipdnn.output_element_sizes = array<i64: 4>,
  hipdnn.pool_size = 512 : i64,
  hipdnn.buffer_offsets = [0],
  hipdnn.buffer_count = 2 : i64
} {
  func.func @main_graph(%ctx: !hip.context,
                        %in: memref<8xf32>) -> memref<8xf32> {
    %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<8xf32>
    return %out : memref<8xf32>
  }
}

// -----

// CHECK: error: hipdnn.buffer_offsets entry 1 is not an integer

module attributes {
  hipdnn.input_count = 1 : i64,
  hipdnn.input_shapes = [array<i64: 8>],
  hipdnn.input_element_sizes = array<i64: 4>,
  hipdnn.output_count = 1 : i64,
  hipdnn.output_shapes = [array<i64: 8>],
  hipdnn.output_element_sizes = array<i64: 4>,
  hipdnn.pool_size = 512 : i64,
  hipdnn.buffer_offsets = [0, "x"],
  hipdnn.buffer_count = 2 : i64
} {
  func.func @main_graph(%ctx: !hip.context,
                        %in: memref<8xf32>) -> memref<8xf32> {
    %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<8xf32>
    return %out : memref<8xf32>
  }
}
