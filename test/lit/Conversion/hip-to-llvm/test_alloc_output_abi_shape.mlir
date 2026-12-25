// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// When a graph output is returned through memref.collapse_shape (the internal
// compute rank is higher than the ONNX / func.return rank), the EP output
// allocator callback (hipdnn_ep_alloc_output) MUST receive the RETURNED rank
// and dims -- not the root alloc rank -- or ORT rejects the pre-bound output
// OrtValue with a shape mismatch ("has shape {252,2560} but the computed
// output shape ... is {1,252,2560}").
//
// The rank-reducing collapse is captured by --hip-use-output-allocator as the
// `hipdnn.abi_shape` / `hipdnn.abi_groups` attrs WHILE collapse_shape is still
// intact, then consumed by --convert-hip-to-llvm. The critical property is that
// this works even after --expand-strided-metadata has decomposed collapse_shape
// into reinterpret_cast + extract_strided_metadata (the real pipeline order):
// the attrs live on the hip.alloc_output op, which that decomposition does not
// touch. (A previous attempt re-derived the shape by walking the view chain in
// the lowering; it silently no-op'd here because the chain no longer exists by
// then -- this test locks in the ordering that regression missed.)

// Producer: the ABI attrs are stamped from the collapse reassociation.
// RUN: hip-mlir-opt %s --hip-use-output-allocator | FileCheck %s --check-prefix=STAMP

// Consumer, REAL pipeline order (decompose collapse_shape, then lower): the
// callback uses the returned (rank-2) shape, proving the attrs survive
// expand-strided-metadata.
// RUN: hip-mlir-opt %s --hip-use-output-allocator --expand-strided-metadata --convert-hip-to-llvm | FileCheck %s --check-prefix=DECOMP

// Lowering only, for cases whose ABI attrs are stamped by hand.
// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s --check-prefix=LOWER

// Vision-encoder-class case: internal rank-3 (both leading dims dynamic),
// ONNX/OGA output rank-2. abi_groups=[2,1] -> external dim0 folds internal
// dims 0,1 (runtime product); external dim1 = internal dim2 (static 2560).
// STAMP-LABEL: func.func @vision_internal3_return2
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64: 2, 1>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: -9223372036854775808, 2560>
//
// DECOMP-LABEL: llvm.func @vision_internal3_return2
// The callback shape array is rank 2, not the internal rank 3 ...
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
// ... and the rank argument passed to the runtime is 2.
// DECOMP:       %[[RANK:.*]] = llvm.mlir.constant(2 : i64) : i64
// DECOMP:       llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %{{.*}}, %{{.*}}, %[[RANK]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @vision_internal3_return2(%ctx: !hip.context, %d0: index, %d1: index)
    -> memref<?x2560xf16> {
  %out = memref.alloc(%d0, %d1) : memref<?x?x2560xf16>
  %ret = memref.collapse_shape %out [[0, 1], [2]]
      : memref<?x?x2560xf16> into memref<?x2560xf16>
  return %ret : memref<?x2560xf16>
}

// Conv-style flatten: internal rank 4, returned rank 2, all static.
// abi_groups=[1,3] -> external dim0 = internal dim0 (1); external dim1 folds
// internal dims 1,2,3 (64*56*56 = 200704).
// STAMP-LABEL: func.func @collapse_static
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64: 1, 3>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: 1, 200704>
//
// DECOMP-LABEL: llvm.func @collapse_static
// The callback shape array is rank 2, not the internal rank 4, and the rank
// argument to the runtime is 2 (proving the collapse rank-reduction is honored).
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
// DECOMP:       %[[RANK2:.*]] = llvm.mlir.constant(2 : i64) : i64
// DECOMP:       llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %{{.*}}, %{{.*}}, %[[RANK2]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @collapse_static(%ctx: !hip.context) -> memref<1x200704xf32> {
  %out = memref.alloc() : memref<1x64x56x56xf32>
  %ret = memref.collapse_shape %out [[0], [1, 2, 3]]
      : memref<1x64x56x56xf32> into memref<1x200704xf32>
  return %ret : memref<1x200704xf32>
}

// DETR logits-style expand: internal rank 2, ONNX return rank 3.
// abi_groups=[2,1] -> ext dim0 static 1, ext dim1 = internal dim0, ext dim2 = 92.
// STAMP-LABEL: func.func @expand_logits
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64: 2, 1>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: 1, -9223372036854775808, 92>
//
// DECOMP-LABEL: llvm.func @expand_logits
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<3 x i64>
// DECOMP:       %[[RANK3:.*]] = llvm.mlir.constant(3 : i64) : i64
// DECOMP:       llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %{{.*}}, %{{.*}}, %[[RANK3]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @expand_logits(%ctx: !hip.context, %n: index) -> memref<1x?x92xf16> {
  %out = memref.alloc(%n) : memref<?x92xf16>
  %ret = memref.expand_shape %out [[0, 1], [2]] output_shape [1, %n, 92]
      : memref<?x92xf16> into memref<1x?x92xf16>
  return %ret : memref<1x?x92xf16>
}

// State-style same-rank reshape: a static [1, 4, 8, 8] buffer returned as
// [1, 1, 1, 256], which takes a collapse and an expand. abi_groups is empty;
// the callback gets the returned rank-4 shape as constants.
// STAMP-LABEL: func.func @static_reshape_chain
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: 1, 1, 1, 256>
//
// DECOMP-LABEL: llvm.func @static_reshape_chain
// DECOMP:       llvm.mlir.constant(256 : i64) : i64
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<4 x i64>
// DECOMP:       %[[RANK4:.*]] = llvm.mlir.constant(4 : i64) : i64
// DECOMP:       llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %{{.*}}, %{{.*}}, %[[RANK4]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @static_reshape_chain(%ctx: !hip.context) -> memref<1x1x1x256xf32> {
  %out = memref.alloc() : memref<1x4x8x8xf32>
  %flat = memref.collapse_shape %out [[0, 1, 2, 3]]
      : memref<1x4x8x8xf32> into memref<256xf32>
  %ret = memref.expand_shape %flat [[0, 1, 2, 3]] output_shape [1, 1, 1, 256]
      : memref<256xf32> into memref<1x1x1x256xf32>
  return %ret : memref<1x1x1x256xf32>
}

// A dynamic external dim beside a static one in the same group (a batched
// linear [B*5, 7] returned as [B, 5, 7]): the callback gets internal / 5, not
// the internal row count.
// STAMP-LABEL: func.func @expand_batch_rows
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64: 2, 1>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: -9223372036854775808, 5, 7>
//
// DECOMP-LABEL: llvm.func @expand_batch_rows
// DECOMP:       %[[FIVE:.*]] = llvm.mlir.constant(5 : i64) : i64
// DECOMP:       %[[B:.*]] = llvm.sdiv %{{.*}}, %[[FIVE]] : i64
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<3 x i64>
// DECOMP:       llvm.store %[[B]], %{{.*}} : i64, !llvm.ptr
func.func @expand_batch_rows(%ctx: !hip.context, %rows: index, %b: index) -> memref<?x5x7xf16> {
  %out = memref.alloc(%rows) : memref<?x7xf16>
  %ret = memref.expand_shape %out [[0, 1], [2]] output_shape [%b, 5, 7]
      : memref<?x7xf16> into memref<?x5x7xf16>
  return %ret : memref<?x5x7xf16>
}

// A one-element buffer returned as a scalar: the reassociation is empty, so
// both attrs are empty and the callback gets rank 0, not the internal rank 2.
// STAMP-LABEL: func.func @collapse_to_scalar
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64>
// STAMP-SAME:    hipdnn.abi_shape = array<i64>
//
// DECOMP-LABEL: llvm.func @collapse_to_scalar
// DECOMP:       llvm.alloca
// DECOMP-NOT:   llvm.store
// DECOMP:       %[[IDX:.*]] = llvm.mlir.constant(0 : i64) : i64
// DECOMP-NEXT:  %[[RANK0:.*]] = llvm.mlir.constant(0 : i64) : i64
// DECOMP-NEXT:  %[[ELEM:.*]] = llvm.mlir.constant(4 : i64) : i64
// DECOMP-NEXT:  llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %[[IDX]], %{{.*}}, %[[RANK0]], %[[ELEM]]) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @collapse_to_scalar(%ctx: !hip.context) -> memref<f32> {
  %out = memref.alloc() : memref<1x1xf32>
  %ret = memref.collapse_shape %out [] : memref<1x1xf32> into memref<f32>
  return %ret : memref<f32>
}

// The reverse: a scalar buffer returned as [1, 1] reports rank 2.
// STAMP-LABEL: func.func @expand_from_scalar
// STAMP:       hip.alloc_output
// STAMP-SAME:    hipdnn.abi_groups = array<i64>
// STAMP-SAME:    hipdnn.abi_shape = array<i64: 1, 1>
//
// DECOMP-LABEL: llvm.func @expand_from_scalar
// DECOMP:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
// DECOMP:       %[[RANK_E:.*]] = llvm.mlir.constant(2 : i64) : i64
// DECOMP:       llvm.call @hipdnn_ep_alloc_output(%{{.*}}, %{{.*}}, %{{.*}}, %[[RANK_E]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> !llvm.ptr
func.func @expand_from_scalar(%ctx: !hip.context) -> memref<1x1xf32> {
  %out = memref.alloc() : memref<f32>
  %ret = memref.expand_shape %out [] output_shape [1, 1]
      : memref<f32> into memref<1x1xf32>
  return %ret : memref<1x1xf32>
}

// The product of a group's static extents overflows int64: no division is
// emitted and the callback falls back to the internal shape. The product wraps
// to a positive 2^33, which a plain `<= 0` check would not catch.
// The attrs are stamped by hand, as hip-use-output-allocator would stamp them
// for an expand of [?, 7] into [?, 8589934592, 2147483649, 7]: the strides of
// that expanded type overflow too, so expand-strided-metadata cannot decompose
// it. What is under test is the overflow guard in the lowering, not the pass
// pipeline's stride computation.
// LOWER-LABEL: llvm.func @expand_static_overflow
// LOWER-NOT:   llvm.sdiv
// LOWER:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
func.func @expand_static_overflow(%ctx: !hip.context, %rows: index)
    -> memref<?x7xf16> {
  %out = hip.alloc_output(%ctx, %rows) {
      hipdnn.abi_groups = array<i64: 3, 1>,
      hipdnn.abi_shape = array<i64: -9223372036854775808, 8589934592,
                                    2147483649, 7>,
      out_idx = 0 : i64} : memref<?x7xf16>
  return %out : memref<?x7xf16>
}
