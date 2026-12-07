// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Negative tests for --hip-use-output-allocator.
//
// A returned view with static non-identity strides that must be copied (for
// example a subview of a graph input) cannot be backed by an output-allocator
// buffer, which always has the identity layout. Every failure is reported while
// planning, before any rewrite, so a failed pass leaves the function as it was.
// The IR printed after the failure shows that: the plain `memref.alloc` of the
// other output is still there and no `hip.alloc_output` was created.
//===----------------------------------------------------------------------===//

// RUN: not hip-mlir-opt --hip-use-output-allocator --split-input-file --mlir-print-ir-after-failure %s 2>&1 | FileCheck %s

// A passthrough view alone: nothing to roll back.

// CHECK: error: cannot return output 0 of type 'memref<4x4xf32, strided<[8, 1]>>' from an identity-layout output allocation
func.func @strided_passthrough(%ctx: !hip.context, %x: memref<8x8xf32>)
    -> memref<4x4xf32, strided<[8, 1]>> {
  %v = memref.subview %x[0, 0] [4, 4] [1, 1]
     : memref<8x8xf32> to memref<4x4xf32, strided<[8, 1]>>
  return %v : memref<4x4xf32, strided<[8, 1]>>
}

// -----

// The failing slot comes after a returned alloc. The alloc must not have been
// rewritten when the error is reported.

// CHECK: error: cannot return output 1 of type 'memref<4x4xf32, strided<[8, 1]>>' from an identity-layout output allocation
// CHECK: IR Dump After UseOutputAllocatorPass Failed
// CHECK: func.func @strided_second_slot
// CHECK: memref.alloc
// CHECK-NOT: hip.alloc_output
func.func @strided_second_slot(%ctx: !hip.context, %x: memref<8x8xf32>)
    -> (memref<4xf32>, memref<4x4xf32, strided<[8, 1]>>) {
  %a = memref.alloc() : memref<4xf32>
  %v = memref.subview %x[0, 0] [4, 4] [1, 1]
     : memref<8x8xf32> to memref<4x4xf32, strided<[8, 1]>>
  return %a, %v : memref<4xf32>, memref<4x4xf32, strided<[8, 1]>>
}

// -----

// A rank-increasing chain with a subview is not described by the callback, so
// the compute buffer stays a memref.alloc and the returned view is copied. That
// copy is impossible for the strided result type, and it is detected before the
// other output is rewritten.

// CHECK: error: cannot return output 1 of type 'memref<8x2x2xf32, strided<[8, 2, 1]>>' from an identity-layout output allocation
// CHECK: IR Dump After UseOutputAllocatorPass Failed
// CHECK: func.func @strided_expand_of_subview
// CHECK: memref.alloc() : memref<4xf32>
// CHECK-NOT: hip.alloc_output
func.func @strided_expand_of_subview(%ctx: !hip.context)
    -> (memref<4xf32>, memref<8x2x2xf32, strided<[8, 2, 1]>>) {
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc() : memref<8x8xf32>
  %s = memref.subview %b[0, 0] [8, 4] [1, 1]
     : memref<8x8xf32> to memref<8x4xf32, strided<[8, 1]>>
  %e = memref.expand_shape %s [[0], [1, 2]] output_shape [8, 2, 2]
     : memref<8x4xf32, strided<[8, 1]>>
       into memref<8x2x2xf32, strided<[8, 2, 1]>>
  return %a, %e : memref<4xf32>, memref<8x2x2xf32, strided<[8, 2, 1]>>
}

// -----

// The external-rank rewrite of a multi-dynamic expand needs its extents to
// dominate the alloc. The check runs while planning, so the alloc returned in
// slot 0 is not rewritten when it fails.

// CHECK: error: external graph-output dimension does not dominate allocation
// CHECK: IR Dump After UseOutputAllocatorPass Failed
// CHECK: func.func @expand_extent_after_alloc
// CHECK: memref.alloc() : memref<4xf32>
// CHECK-NOT: hip.alloc_output
func.func @expand_extent_after_alloc(%ctx: !hip.context, %n: index)
    -> (memref<4xf32>, memref<?x?x4xf16>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc(%n) : memref<?x4xf16>
  %d = memref.dim %b, %c0 : memref<?x4xf16>
  %e = memref.expand_shape %b [[0, 1], [2]] output_shape [%d, %n, 4]
     : memref<?x4xf16> into memref<?x?x4xf16>
  return %a, %e : memref<4xf32>, memref<?x?x4xf16>
}
