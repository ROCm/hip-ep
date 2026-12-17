// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// A hip.gather carrying `hip.row_window` (GgmlToHip's FuseGatherSliceCast):
// f16 rows of the innermost axis but one, narrowed to columns [8, 12) and
// widened to f32, is one wrap_gather_rows_window call, not wrap_gather.
module {
  func.func @row_window(%ctx: !hip.context, %data: memref<2x6x12xf16, 1>,
                        %indices: memref<3xi32, 1>,
                        %output: memref<2x3x4xf32, 1>) {
    hip.gather(%ctx)
        ins(%data, %indices : memref<2x6x12xf16, 1>, memref<3xi32, 1>)
        outs(%output : memref<2x3x4xf32, 1>)
        {axis = 1 : i64, hip.row_window = array<i64: 8, 4>}
    return
  }
}

// The window's offset (8, the only 8 here) is the 8th argument.
// CHECK-LABEL: llvm.func @row_window
// CHECK-NOT: llvm.call @wrap_gather(
// CHECK: %[[OFF:.*]] = llvm.mlir.constant(8 : i64) : i64
// CHECK: llvm.call @wrap_gather_rows_window(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[OFF]], %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
// CHECK-NOT: llvm.call @wrap_gather
