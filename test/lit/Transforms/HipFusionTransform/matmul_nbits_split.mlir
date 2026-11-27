// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// A hip.matmul_nbits read only through last-axis slices that tile [0, N)
// becomes one hip.matmul_nbits per slice, each reading its rows of the shared
// weights through row_offset, when 2 * N > (pieces - 1) * K.

// CHECK-LABEL: func.func @split_qkv_z
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x?x2560xf16>, %[[B:.*]]: tensor<16384x80x16xui8>, %[[S:.*]]: tensor<16384x80xf16>)
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[Q:.*]] = hip.matmul_nbits(%[[CTX]]) ins(%[[A]], %[[B]], %[[S]] : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%{{.*}} : tensor<?x?x10240xf16>)
// CHECK-SAME: N = 10240 : i64
// CHECK-NOT: row_offset
// CHECK-SAME: : tensor<?x?x10240xf16>
// CHECK: %[[Z:.*]] = hip.matmul_nbits(%[[CTX]]) ins(%[[A]], %[[B]], %[[S]] : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%{{.*}} : tensor<?x?x6144xf16>)
// CHECK-SAME: N = 6144 : i64
// CHECK-SAME: row_offset = 10240 : i64
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[Q]], %[[Z]], %[[Q]]
func.func @split_qkv_z(%ctx: !hip.context, %a: tensor<?x?x2560xf16>,
                       %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>)
    -> (tensor<?x?x10240xf16>, tensor<?x?x6144xf16>, tensor<?x?x10240xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %a, %c0 : tensor<?x?x2560xf16>
  %d1 = tensor.dim %a, %c1 : tensor<?x?x2560xf16>
  %e = tensor.empty(%d0, %d1) : tensor<?x?x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<?x?x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<?x?x16384xf16>
  %y0 = tensor.dim %y, %c0 : tensor<?x?x16384xf16>
  %y1 = tensor.dim %y, %c1 : tensor<?x?x16384xf16>
  %q = tensor.extract_slice %y[0, 0, 0] [%y0, %y1, 10240] [1, 1, 1] : tensor<?x?x16384xf16> to tensor<?x?x10240xf16>
  %z = tensor.extract_slice %y[0, 0, 10240] [%y0, %y1, 6144] [1, 1, 1] : tensor<?x?x16384xf16> to tensor<?x?x6144xf16>
  // Repeated slice: shares the first piece.
  %q2 = tensor.extract_slice %y[0, 0, 0] [%y0, %y1, 10240] [1, 1, 1] : tensor<?x?x16384xf16> to tensor<?x?x10240xf16>
  return %q, %z, %q2 : tensor<?x?x10240xf16>, tensor<?x?x6144xf16>, tensor<?x?x10240xf16>
}

// -----

// Flattened packed zero points ([N * 40] ui8) and a bias are offset by their
// own row sizes; each piece keeps the shared operands.

// CHECK-LABEL: func.func @split_zp_bias
// CHECK: hip.matmul_nbits
// CHECK-SAME: zero_points(%{{.*}} : tensor<655360xui8>) bias(%{{.*}} : tensor<16384xf16>)
// CHECK-SAME: N = 10240 : i64
// CHECK: hip.matmul_nbits
// CHECK-SAME: zero_points(%{{.*}} : tensor<655360xui8>) bias(%{{.*}} : tensor<16384xf16>)
// CHECK-SAME: N = 6144 : i64
// CHECK-SAME: row_offset = 10240 : i64
// CHECK-NOT: tensor.extract_slice
func.func @split_zp_bias(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                         %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>,
                         %zp: tensor<655360xui8>, %bias: tensor<16384xf16>)
    -> (tensor<1x8x10240xf16>, tensor<1x8x6144xf16>) {
  %e = tensor.empty() : tensor<1x8x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) zero_points(%zp : tensor<655360xui8>) bias(%bias : tensor<16384xf16>) outs(%e : tensor<1x8x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 1 : i64} : tensor<1x8x16384xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 8, 10240] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x10240xf16>
  %r = tensor.extract_slice %y[0, 0, 10240] [1, 8, 6144] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x6144xf16>
  return %p, %r : tensor<1x8x10240xf16>, tensor<1x8x6144xf16>
}

// -----

// A split at row 10244 would start the bias at byte 20488, which is not
// 16-byte aligned.

// CHECK-LABEL: func.func @decline_unaligned
// CHECK: hip.matmul_nbits
// CHECK-SAME: N = 16384 : i64
// CHECK-NOT: row_offset
func.func @decline_unaligned(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                             %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>,
                             %bias: tensor<16384xf16>)
    -> (tensor<1x8x10244xf16>, tensor<1x8x6140xf16>) {
  %e = tensor.empty() : tensor<1x8x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) bias(%bias : tensor<16384xf16>) outs(%e : tensor<1x8x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<1x8x16384xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 8, 10244] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x10244xf16>
  %r = tensor.extract_slice %y[0, 0, 10244] [1, 8, 6140] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x6140xf16>
  return %p, %r : tensor<1x8x10244xf16>, tensor<1x8x6140xf16>
}

// -----

// Two 48-wide pieces against K = 2560: re-reading A costs more than the
// 96-column copy saves.

// CHECK-LABEL: func.func @decline_gate
// CHECK: hip.matmul_nbits
// CHECK-SAME: N = 96 : i64
// CHECK: tensor.extract_slice
// CHECK: tensor.extract_slice
func.func @decline_gate(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                        %b: tensor<96x80x16xui8>, %s: tensor<96x80xf16>)
    -> (tensor<1x8x48xf16>, tensor<1x8x48xf16>) {
  %e = tensor.empty() : tensor<1x8x96xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<96x80x16xui8>, tensor<96x80xf16>) outs(%e : tensor<1x8x96xf16>) {K = 2560 : i64, N = 96 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<1x8x96xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 8, 48] [1, 1, 1] : tensor<1x8x96xf16> to tensor<1x8x48xf16>
  %r = tensor.extract_slice %y[0, 0, 48] [1, 8, 48] [1, 1, 1] : tensor<1x8x96xf16> to tensor<1x8x48xf16>
  return %p, %r : tensor<1x8x48xf16>, tensor<1x8x48xf16>
}

// -----

// The slices leave [6144, 16384) unread, so they do not tile the output.

// CHECK-LABEL: func.func @decline_gap
// CHECK: hip.matmul_nbits
// CHECK-SAME: N = 16384 : i64
// CHECK-NOT: row_offset
func.func @decline_gap(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                       %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>)
    -> (tensor<1x8x4096xf16>, tensor<1x8x2048xf16>) {
  %e = tensor.empty() : tensor<1x8x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<1x8x16384xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 8, 4096] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x4096xf16>
  %r = tensor.extract_slice %y[0, 0, 4096] [1, 8, 2048] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x2048xf16>
  return %p, %r : tensor<1x8x4096xf16>, tensor<1x8x2048xf16>
}

// -----

// A whole-output consumer keeps the full GEMM.

// CHECK-LABEL: func.func @decline_whole_use
// CHECK: hip.matmul_nbits
// CHECK-SAME: N = 16384 : i64
// CHECK-NOT: row_offset
func.func @decline_whole_use(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                             %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>)
    -> (tensor<1x8x10240xf16>, tensor<1x8x6144xf16>, tensor<1x8x16384xf16>) {
  %e = tensor.empty() : tensor<1x8x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<1x8x16384xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 8, 10240] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x10240xf16>
  %r = tensor.extract_slice %y[0, 0, 10240] [1, 8, 6144] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x6144xf16>
  return %p, %r, %y : tensor<1x8x10240xf16>, tensor<1x8x6144xf16>, tensor<1x8x16384xf16>
}

// -----

// Slicing a leading axis is not a column split.

// CHECK-LABEL: func.func @decline_leading_slice
// CHECK: hip.matmul_nbits
// CHECK-SAME: N = 16384 : i64
// CHECK-NOT: row_offset
func.func @decline_leading_slice(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                                 %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>)
    -> (tensor<1x4x10240xf16>, tensor<1x8x6144xf16>) {
  %e = tensor.empty() : tensor<1x8x16384xf16>
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x16384xf16>) {K = 2560 : i64, N = 16384 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64} : tensor<1x8x16384xf16>
  %p = tensor.extract_slice %y[0, 0, 0] [1, 4, 10240] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x4x10240xf16>
  %r = tensor.extract_slice %y[0, 0, 10240] [1, 8, 6144] [1, 1, 1] : tensor<1x8x16384xf16> to tensor<1x8x6144xf16>
  return %p, %r : tensor<1x4x10240xf16>, tensor<1x8x6144xf16>
}
