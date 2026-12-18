// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify `memref.copy` is lowered to one of our runtime helpers
// (`wrap_hipMemcpyAsync` for fully-dense d2d, `wrap_hipMemcpy2DAsync` for
// pitched 2D copies with wide rows, `wrap_strided_copy` for degenerate
// pitched 2D copies with thin rows over a large height) and never falls
// through to MLIR's default `MemRef -> LLVM` lowering, which would emit an
// external `memrefCopy` C-runner-utils call that we do not link.
//
// The pitched 2D path covers the canonical `tensor.insert_slice` ->
// `memref.subview + memref.copy` shape produced by ONNX Concat / Split
// bufferization on a non-zero axis: the destination is a subview into a
// parent buffer (outer stride keeps parent's pitch, inner suffix dense),
// the source is a dense input. Either side may be a strided subview as
// long as both share a common contiguous suffix.
// ============================================================================

// RUN: hip-mlir-opt --convert-hip-to-llvm --split-input-file %s | FileCheck %s

// -----

// Test 1: fully dense d2d copy of a rank-2 memref. Both src and dst are
// identity-layout dense memrefs -> single `wrap_hipMemcpyAsync` call.
//
// CHECK-LABEL: llvm.func @copy_dense_2d
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
// CHECK-NOT:     llvm.call @wrap_hipMemcpy2DAsync
func.func @copy_dense_2d(%ctx: !hip.context,
                         %src: memref<4x8xf16>,
                         %dst: memref<4x8xf16>) {
  memref.copy %src, %dst : memref<4x8xf16> to memref<4x8xf16>
  return
}

// -----

// Test 2: pitched 2D copy from a strided subview source into a dense
// destination (the canonical Split / promote-strided-operands pattern).
// `src` has strides [262144, 2048, 1] (the slice's stride[1] = 2048 is
// the parent's pitch, not the slice's dense pitch 1024); `dst` is dense
// row-major. Expect `wrap_hipMemcpy2DAsync`, NOT a plain memcpy or the
// memrefCopy fallback.
//
// CHECK-LABEL: llvm.func @copy_strided_src_dense_dst
// CHECK:         llvm.call @wrap_hipMemcpy2DAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_strided_src_dense_dst(
    %ctx: !hip.context,
    %src: memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>,
    %dst: memref<1x128x1024xf16>) {
  memref.copy %src, %dst
      : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>
        to memref<1x128x1024xf16>
  return
}

// -----

// Test 3: pitched 2D copy from a dense source into a strided subview
// destination -- the canonical onnx.Concat axis>0 pattern. Bufferization
// of `tensor.insert_slice` along axis=1 produces a `memref.subview` with
// strides inherited from the parent (here parent shape [2,256,64,64]
// concatenated of two halves; the slice covers half along axis=1, so
// dst.strides[0] = 1048576 keeps the parent pitch). Source is the full
// dense input. Pre-fix this fell through to MLIR's default lowering,
// emitting an undefined `memrefCopy` symbol at link time.
//
// The batch dim has extent 2 so the parent pitch really does break the
// destination into rows; with a batch of 1 there is nothing between the
// rows and the flat path above claims the copy instead.
//
// CHECK-LABEL: llvm.func @copy_dense_src_strided_dst_concat
// CHECK:         llvm.call @wrap_hipMemcpy2DAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_dense_src_strided_dst_concat(
    %ctx: !hip.context,
    %src: memref<2x128x64x64xf16>,
    %dst: memref<2x128x64x64xf16, strided<[1048576, 4096, 64, 1], offset: 0>>) {
  memref.copy %src, %dst
      : memref<2x128x64x64xf16>
        to memref<2x128x64x64xf16, strided<[1048576, 4096, 64, 1], offset: 0>>
  return
}

// -----

// Test 4: pitched 2D copy from a dense source into a strided subview
// destination at a NON-ZERO offset (second slice of a 2-input Concat).
// `extractMemRefDataPtr` must factor the descriptor offset (524288) into
// the destination pointer so the copy lands at the second half of the
// parent buffer.
//
// CHECK-LABEL: llvm.func @copy_dense_src_strided_dst_concat_offset
// CHECK:         llvm.call @wrap_hipMemcpy2DAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_dense_src_strided_dst_concat_offset(
    %ctx: !hip.context,
    %src: memref<2x128x64x64xf16>,
    %dst: memref<2x128x64x64xf16, strided<[1048576, 4096, 64, 1], offset: 524288>>) {
  memref.copy %src, %dst
      : memref<2x128x64x64xf16>
        to memref<2x128x64x64xf16, strided<[1048576, 4096, 64, 1], offset: 524288>>
  return
}

// -----

// Test 5: rank-1 dense copy is still handled by the plain memcpy path
// (no pitched 2D fallback needed).
//
// CHECK-LABEL: llvm.func @copy_dense_1d
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
// CHECK-NOT:     llvm.call @wrap_hipMemcpy2DAsync
func.func @copy_dense_1d(%ctx: !hip.context,
                         %src: memref<256xf32>,
                         %dst: memref<256xf32>) {
  memref.copy %src, %dst : memref<256xf32> to memref<256xf32>
  return
}

// -----

// Test 6: DEGENERATE pitched 2D -- a dense source scattered into a strided
// destination with a 1-element contiguous row over a very large height. This
// is the sinusoidal position-embedding interleave: Concat(unsqueeze(sin),
// unsqueeze(cos), axis=last) bufferizes to a copy of `memref<...x64x1>` into
// one half (stride 2) of the `...x64x2` parent. splitDim lands on the last
// dim -> widthElems=1 (widthBytes=2), height=40000, dstPitch=2 elems. Because
// the row is thin (<= 256B) and the height is large (>= 256), this must lower
// to the parallel `wrap_strided_copy` kernel, NOT the per-row
// `wrap_hipMemcpy2DAsync` (which serializes into 40000 micro-transfers).
//
// CHECK-LABEL: llvm.func @copy_degenerate_thin_interleave
// CHECK:         llvm.call @wrap_strided_copy({{.*}}) :
// CHECK-NOT:     llvm.call @wrap_hipMemcpy2DAsync
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_degenerate_thin_interleave(
    %ctx: !hip.context,
    %src: memref<1x25x25x64x1xf16>,
    %dst: memref<1x25x25x64x1xf16, strided<[80000, 3200, 128, 2, 1], offset: 0>>) {
  memref.copy %src, %dst
      : memref<1x25x25x64x1xf16>
        to memref<1x25x25x64x1xf16, strided<[80000, 3200, 128, 2, 1], offset: 0>>
  return
}

// -----

// Test 7: dense copy whose extents are only known at runtime -- the
// `[1, 8, max_seq_len, 128]` KV cache a decoder graph writes to a graph
// output. An identity layout stays contiguous whatever its extents are, so
// this is still one flat transfer; only the byte count comes from the
// descriptor. A dynamic dim used to fail the static-stride check and drop the
// op into MLIR's default lowering, whose host memcpy faults on device pointers.
//
// CHECK-LABEL: llvm.func @copy_dense_dynamic_kv_cache
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_dense_dynamic_kv_cache(
    %ctx: !hip.context,
    %src: memref<1x8x?x128xf16>,
    %dst: memref<1x8x?x128xf16>) {
  memref.copy %src, %dst : memref<1x8x?x128xf16> to memref<1x8x?x128xf16>
  return
}

// -----

// Test 8: rank-1 single-element window into a larger row -- a Split of a
// `1x8` row into eight scalars bufferizes to `subview + collapse_shape`, so
// each slice carries the parent pitch (stride 8) over a single element. A
// dimension of extent 1 spans nothing, so the stride cannot introduce a hole
// and this is one flat transfer. The pitched 2D path cannot express a rank-1
// copy, so rejecting it here dropped the op into MLIR's default lowering,
// which loads and stores device memory on the host and faults at inference.
//
// CHECK-LABEL: llvm.func @copy_unit_extent_strided_1d
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_unit_extent_strided_1d(
    %ctx: !hip.context,
    %src: memref<1xf32, strided<[8], offset: 4>>,
    %dst: memref<1xf32>) {
  memref.copy %src, %dst
      : memref<1xf32, strided<[8], offset: 4>> to memref<1xf32>
  return
}

// -----

// Test 9: the same unit-extent reasoning across ranks -- a `1x1` window into
// a `1x8` buffer. Only dimensions wider than one element constrain the
// strides, so this too is a flat transfer rather than a 1-element pitched
// copy.
//
// CHECK-LABEL: llvm.func @copy_unit_extent_strided_2d
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.call @wrap_hipMemcpy2DAsync
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_unit_extent_strided_2d(
    %ctx: !hip.context,
    %src: memref<1x1xf32>,
    %dst: memref<1x1xf32, strided<[8, 1], offset: 2>>) {
  memref.copy %src, %dst
      : memref<1x1xf32> to memref<1x1xf32, strided<[8, 1], offset: 2>>
  return
}

// -----

// Test 10: an output subview can have a dynamic outer stride even though the
// copied slice has a statically-singleton outer dimension. That stride cannot
// affect any accessed address, so this copy is effectively dense and must use
// device-to-device memcpy. Falling through to the default lowering emits a host
// llvm.memcpy on device pointers and crashes at runtime.
//
// CHECK-LABEL: llvm.func @copy_singleton_dynamic_outer_stride
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_singleton_dynamic_outer_stride(
    %ctx: !hip.context,
    %src: memref<1x4x64xf32>,
    %dst: memref<1x4x64xf32, strided<[?, 64, 1]>>) {
  memref.copy %src, %dst
      : memref<1x4x64xf32>
        to memref<1x4x64xf32, strided<[?, 64, 1]>>
  return
}

// -----

// Test 11: canonicalization must derive a singleton dimension's effective
// stride from the actual inner stride, not from a dense shape product. This
// preserves a padded row layout and allows a device-to-device pitched copy.
//
// CHECK-LABEL: llvm.func @copy_singleton_dynamic_outer_stride_with_padding
// CHECK:         llvm.call @wrap_hipMemcpy2DAsync({{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_singleton_dynamic_outer_stride_with_padding(
    %ctx: !hip.context,
    %src: memref<1x4x64xf32>,
    %dst: memref<1x4x64xf32, strided<[?, 80, 1]>>) {
  memref.copy %src, %dst
      : memref<1x4x64xf32>
        to memref<1x4x64xf32, strided<[?, 80, 1]>>
  return
}

// -----

// Test 12: a copy whose sides differ only in which dimensions are static --
// the SSD postprocessor loop copies a `?x100x91` view into a `1x100x91`
// per-iteration buffer. memref.copy guarantees equal runtime extents, so the
// static side fixes the shape and this is one flat device transfer. Rejecting
// the mismatch dropped it into the default lowering's host memcpy, which
// faulted inside ucrtbase on the device pointers.
//
// CHECK-LABEL: llvm.func @copy_dynamic_to_static_extent
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_dynamic_to_static_extent(
    %ctx: !hip.context,
    %src: memref<?x100x91xf32>,
    %dst: memref<1x100x91xf32>) {
  memref.copy %src, %dst : memref<?x100x91xf32> to memref<1x100x91xf32>
  return
}

// -----

// A bool memref is stored as one byte per element, so its copy stays a device
// transfer instead of falling back to a host memcpy.
//
// CHECK-LABEL: llvm.func @copy_dense_bool
// CHECK:         %[[BYTES:.*]] = llvm.mlir.constant(6400 : i64) : i64
// CHECK:         llvm.call @wrap_hipMemcpyAsync({{.*}}%[[BYTES]]{{.*}}) :
// CHECK-NOT:     llvm.intr.memcpy
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_dense_bool(%ctx: !hip.context,
                           %src: memref<1x6400xi1>,
                           %dst: memref<1x6400xi1>) {
  memref.copy %src, %dst : memref<1x6400xi1> to memref<1x6400xi1>
  return
}

// -----

// The pitched 2D path also accepts a bool memref (one byte per element).
//
// CHECK-LABEL: llvm.func @copy_strided_src_dense_dst_bool
// CHECK:         llvm.call @wrap_hipMemcpy2DAsync({{.*}}) :
// CHECK-NOT:     llvm.call @memrefCopy
func.func @copy_strided_src_dense_dst_bool(
    %ctx: !hip.context,
    %src: memref<1x128x1024xi1, strided<[262144, 2048, 1], offset: 1024>>,
    %dst: memref<1x128x1024xi1>) {
  memref.copy %src, %dst
      : memref<1x128x1024xi1, strided<[262144, 2048, 1], offset: 1024>>
        to memref<1x128x1024xi1>
  return
}
