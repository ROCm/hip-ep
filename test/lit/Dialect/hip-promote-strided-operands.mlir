// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// FileCheck tests for --hip-promote-strided-operands.
//
// The pass inserts memref.alloc + memref.copy + memref.dealloc for each
// non-identity-layout DPS-input memref, regardless of the operation's dialect.
// A floating-point input whose layout may be dense at runtime is copied only
// under `hip.is_contiguous` failing, and otherwise read in place through
// `hip.contiguous_alias`, provided the consumer's outputs are proven not to
// share its buffer. DPS-init operands and identity-layout inputs are left
// untouched.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s

// ----------------------------------------------------------------------------
// Positive: a non-identity-layout subview feeding hip.sigmoid is copied into
// an identity-layout allocation, consumed, then deallocated.
//
// Models the bug pattern from onnx.Split -> onnx.Sigmoid: bufferization
// produces memref.subview with offset/stride layout, which would otherwise
// be silently flattened to a base pointer at LLVM lowering time.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @sigmoid_promotes_strided_input
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[SRC:.*]]: memref<1x128x2048xf16>,
// CHECK-SAME:     %[[OUT:.*]]: memref<1x128x1024xf16>)
// CHECK:         %[[SV:.*]] = memref.subview %[[SRC]]
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         memref.copy %[[SV]], %[[TMP]]
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[TMP]] : memref<1x128x1024xf16>) outs(%[[OUT]] : memref<1x128x1024xf16>)
// CHECK:         memref.dealloc %[[TMP]]
// CHECK:         return
func.func @sigmoid_promotes_strided_input(
    %ctx: !hip.context,
    %src: memref<1x128x2048xf16>,
    %out: memref<1x128x1024xf16>) {
  %sv = memref.subview %src[0, 0, 1024][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>
  hip.sigmoid(%ctx)
    ins(%sv : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// Negative: a hip.sigmoid with an identity-layout input is not rewritten.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @sigmoid_contiguous_input_untouched
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[IN:.*]]: memref<1x128x1024xf16>,
// CHECK-SAME:     %[[OUT:.*]]: memref<1x128x1024xf16>)
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[IN]] : memref<1x128x1024xf16>) outs(%[[OUT]] : memref<1x128x1024xf16>)
// CHECK-NOT:     memref.dealloc
// CHECK:         return
func.func @sigmoid_contiguous_input_untouched(
    %ctx: !hip.context,
    %in: memref<1x128x1024xf16>,
    %out: memref<1x128x1024xf16>) {
  hip.sigmoid(%ctx) ins(%in : memref<1x128x1024xf16>)
                    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// Multiple non-identity-layout inputs: a hip.add with two subview operands gets
// two independent promotions (separate allocs, copies, and deallocs).
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @add_promotes_both_inputs
// CHECK:         %[[SVA:.*]] = memref.subview
// CHECK:         %[[SVB:.*]] = memref.subview
// CHECK:         %[[TA:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         memref.copy %[[SVA]], %[[TA]]
// CHECK:         %[[TB:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         memref.copy %[[SVB]], %[[TB]]
// CHECK:         hip.add{{.*}}ins(%[[TA]], %[[TB]]
// CHECK:         memref.dealloc %[[TA]]
// CHECK:         memref.dealloc %[[TB]]
func.func @add_promotes_both_inputs(
    %ctx: !hip.context,
    %a: memref<1x128x2048xf16>,
    %b: memref<1x128x2048xf16>,
    %out: memref<1x128x1024xf16>) {
  %sva = memref.subview %a[0, 0, 0][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1]>>
  %svb = memref.subview %b[0, 0, 1024][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>
  hip.add(%ctx)
    ins(%sva, %svb : memref<1x128x1024xf16, strided<[262144, 2048, 1]>>,
                     memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// DPS-init operands are outside this pass's scope. Even when presented with a
// non-identity layout, the init is not rewritten: safe output promotion would
// require copy-back and preservation of any read-before-write semantics.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @strided_output_left_alone
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.sigmoid({{.*}}) ins({{.*}}) outs(%[[SV]]
// CHECK-NOT:     memref.dealloc
func.func @strided_output_left_alone(
    %ctx: !hip.context,
    %in: memref<1x128x1024xf16>,
    %dst: memref<1x128x2048xf16>) {
  %sv_out = memref.subview %dst[0, 0, 1024][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>
  hip.sigmoid(%ctx)
    ins(%in : memref<1x128x1024xf16>)
    outs(%sv_out : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>)
  return
}

// ----------------------------------------------------------------------------
// Function-argument with a strided layout (no defining op) is still promoted.
//
// This is the key generality difference vs upstream linalg::promoteSubViews,
// which keys on `isa<memref::SubViewOp>(operand.getDefiningOp())` and would
// miss this case.  Our predicate is type-based, so any non-identity layout
// triggers promotion regardless of how it was produced.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @func_arg_strided_promoted
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[SRC:.*]]: memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>,
// CHECK-SAME:     %[[OUT:.*]]: memref<1x128x1024xf16>)
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         memref.copy %[[SRC]], %[[TMP]]
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[TMP]] : memref<1x128x1024xf16>) outs(%[[OUT]] : memref<1x128x1024xf16>)
// CHECK:         memref.dealloc %[[TMP]]
func.func @func_arg_strided_promoted(
    %ctx: !hip.context,
    %src: memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>,
    %out: memref<1x128x1024xf16>) {
  hip.sigmoid(%ctx)
    ins(%src : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// memref.reinterpret_cast with a non-zero offset produces a non-identity
// layout that must be promoted.
//
// Models the pattern from hip-optimize-memrefs buffer-reuse: a single backing
// allocation can be re-bound at multiple offsets for non-overlapping live
// ranges. The strides are packed, so only the runtime alignment of the offset
// view decides between reading it in place and copying it.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @reinterpret_cast_with_offset_promoted
// CHECK:         %[[RC:.*]] = memref.reinterpret_cast
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[RC]] {alignment = 16 : i64}
// CHECK:         %[[STRIDED:.*]] = arith.xori %[[DENSE]], %true
// CHECK:         scf.if %[[STRIDED]] {
// CHECK-NEXT:      memref.copy %[[RC]], %[[TMP]]
// CHECK-NEXT:    }
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[RC]]
// CHECK-SAME:      to memref<1x128x1024xf16>
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]], %[[ALIAS]], %[[TMP]]
// CHECK:         hip.sigmoid({{.*}}) ins(%[[IN]] : memref<1x128x1024xf16>)
// CHECK:         memref.dealloc %[[TMP]]
func.func @reinterpret_cast_with_offset_promoted(
    %ctx: !hip.context,
    %out: memref<1x128x1024xf16>) {
  %src = memref.alloc() : memref<1x128x4096xf16>
  %rc = memref.reinterpret_cast %src
      to offset: [131072], sizes: [1, 128, 1024], strides: [131072, 1024, 1]
      : memref<1x128x4096xf16>
        to memref<1x128x1024xf16, strided<[131072, 1024, 1], offset: 131072>>
  hip.sigmoid(%ctx)
    ins(%rc : memref<1x128x1024xf16, strided<[131072, 1024, 1], offset: 131072>>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// Dynamic shape: collectDynamicSizes() must emit one memref.dim per dynamic
// dimension and forward those sizes to memref.alloc.
//
// Source has a dynamic outer dim and a dynamic offset (after subview).  The
// promoted alloc keeps the dynamic shape under identity layout and needs the
// dim sizes as operands.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @dynamic_shape_promoted
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[DIM:.*]] = memref.dim %[[SV]]
// CHECK:         %[[TMP:.*]] = memref.alloc(%[[DIM]]) : memref<?x128xf16>
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[SV]]
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy %[[SV]], %[[TMP]]
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[SV]]
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]], %[[ALIAS]], %[[TMP]] : memref<?x128xf16>
// CHECK:         hip.sigmoid({{.*}}) ins(%[[IN]] : memref<?x128xf16>)
// CHECK:         memref.dealloc %[[TMP]]
func.func @dynamic_shape_promoted(
    %ctx: !hip.context,
    %n: index,
    %out: memref<?x128xf16>,
    %off: index,
    %sz: index) {
  %src = memref.alloc(%n) : memref<?x128xf16>
  %sv = memref.subview %src[%off, 0][%sz, 128][1, 1]
      : memref<?x128xf16>
        to memref<?x128xf16, strided<[128, 1], offset: ?>>
  hip.sigmoid(%ctx)
    ins(%sv : memref<?x128xf16, strided<[128, 1], offset: ?>>)
    outs(%out : memref<?x128xf16>)
  return
}

// ----------------------------------------------------------------------------
// A head slice of a fused projection keeps the parent's row pitch, so it is
// strided whenever the dynamic batch or sequence extents exceed 1. When both
// are 1 the slice is one packed block and the consumer reads it in place.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @dynamic_unit_extents_may_be_dense
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[SV]] {alignment = 16 : i64}
// CHECK-SAME:      : memref<?x?x2048xf16, strided<[?, 6144, 1], offset: 2048>>
// CHECK:         scf.if
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[SV]]
// CHECK-SAME:      to memref<?x?x2048xf16>
// CHECK:         arith.select %[[DENSE]], %[[ALIAS]]
func.func @dynamic_unit_extents_may_be_dense(
    %ctx: !hip.context,
    %out: memref<?x?x2048xf16>,
    %b: index,
    %s: index) {
  %src = memref.alloc(%b, %s) : memref<?x?x6144xf16>
  %sv = memref.subview %src[0, 0, 2048][%b, %s, 2048][1, 1, 1]
      : memref<?x?x6144xf16>
        to memref<?x?x2048xf16, strided<[?, 6144, 1], offset: 2048>>
  hip.sigmoid(%ctx)
    ins(%sv : memref<?x?x2048xf16, strided<[?, 6144, 1], offset: 2048>>)
    outs(%out : memref<?x?x2048xf16>)
  return
}

// ----------------------------------------------------------------------------
// Memory-space preservation: the promoted allocation must inherit the source
// memory space rather than silently falling back to the default.
//
// makeIdentityLayoutType preserves sourceType.getMemorySpace(); this test pins
// that behavior across future refactors.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @memory_space_preserved
// CHECK:         memref.alloc() : memref<1x128x1024xf16, 1>
func.func @memory_space_preserved(
    %ctx: !hip.context,
    %src: memref<1x128x2048xf16, 1>,
    %out: memref<1x128x1024xf16, 1>) {
  %sv = memref.subview %src[0, 0, 1024][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16, 1>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>, 1>
  hip.sigmoid(%ctx)
    ins(%sv : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>, 1>)
    outs(%out : memref<1x128x1024xf16, 1>)
  return
}

// ----------------------------------------------------------------------------
// Mixed inputs: only the strided operand is promoted; the already-contiguous
// operand is passed through unchanged.  Validates that the per-operand
// decision in the input loop doesn't over- or under-promote.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @mixed_strided_and_contiguous_inputs
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[A:.*]]: memref<1x128x2048xf16>,
// CHECK-SAME:     %[[B:.*]]: memref<1x128x1024xf16>,
// CHECK-SAME:     %[[OUT:.*]]: memref<1x128x1024xf16>)
// CHECK:         %[[SV:.*]] = memref.subview %[[A]]
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK:         memref.copy %[[SV]], %[[TMP]]
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.add(%[[CTX]]) ins(%[[TMP]], %[[B]]
// CHECK:         memref.dealloc %[[TMP]]
// CHECK-NOT:     memref.dealloc
func.func @mixed_strided_and_contiguous_inputs(
    %ctx: !hip.context,
    %a: memref<1x128x2048xf16>,
    %b: memref<1x128x1024xf16>,
    %out: memref<1x128x1024xf16>) {
  %sv = memref.subview %a[0, 0, 1024][1, 128, 1024][1, 1, 1]
      : memref<1x128x2048xf16>
        to memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>
  hip.add(%ctx)
    ins(%sv, %b : memref<1x128x1024xf16, strided<[262144, 2048, 1], offset: 1024>>,
                  memref<1x128x1024xf16>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// MatMul lowering extracts bare pointers, so both DPS-input matrices must have
// identity layout. This case exercises non-contiguous strides for A, which is
// always copied, and canonical strides with a non-zero offset for B, which is
// copied only when its runtime view is misaligned. The identity-layout DPS
// init remains unchanged.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @matmul_promotes_strided_inputs
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[A_PARENT:.*]]: memref<2x8xf16>,
// CHECK-SAME:     %[[OUT:.*]]: memref<2x3xf16>)
// CHECK:         %[[B_PARENT:.*]] = memref.alloc() : memref<8x3xf16>
// CHECK:         %[[A_SV:.*]] = memref.subview %[[A_PARENT]]
// CHECK:         %[[B_SV:.*]] = memref.subview %[[B_PARENT]]
// CHECK:         %[[A_TMP:.*]] = memref.alloc() : memref<2x4xf16>
// CHECK-NEXT:    memref.copy %[[A_SV]], %[[A_TMP]]
// CHECK:         %[[B_TMP:.*]] = memref.alloc() : memref<4x3xf16>
// CHECK:         %[[B_DENSE:.*]] = hip.is_contiguous %[[B_SV]]
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy %[[B_SV]], %[[B_TMP]]
// CHECK:         %[[B_ALIAS:.*]] = hip.contiguous_alias %[[B_SV]]
// CHECK:         %[[B_IN:.*]] = arith.select %[[B_DENSE]], %[[B_ALIAS]], %[[B_TMP]]
// CHECK:         hip.matmul(%[[CTX]])
// CHECK-SAME:      ins(%[[A_TMP]], %[[B_IN]] : memref<2x4xf16>, memref<4x3xf16>)
// CHECK-SAME:      outs(%[[OUT]] : memref<2x3xf16>)
// CHECK:         memref.dealloc %[[A_TMP]]
// CHECK:         memref.dealloc %[[B_TMP]]
// CHECK:         return
func.func @matmul_promotes_strided_inputs(
    %ctx: !hip.context,
    %a_parent: memref<2x8xf16>,
    %out: memref<2x3xf16>) {
  %b_parent = memref.alloc() : memref<8x3xf16>
  %a = memref.subview %a_parent[0, 4][2, 4][1, 1]
      : memref<2x8xf16>
        to memref<2x4xf16, strided<[8, 1], offset: 4>>
  %b = memref.subview %b_parent[4, 0][4, 3][1, 1]
      : memref<8x3xf16>
        to memref<4x3xf16, strided<[3, 1], offset: 12>>
  hip.matmul(%ctx)
    ins(%a, %b : memref<2x4xf16, strided<[8, 1], offset: 4>>,
                 memref<4x3xf16, strided<[3, 1], offset: 12>>)
    outs(%out : memref<2x3xf16>)
  return
}

// ----------------------------------------------------------------------------
// Interface selection: linalg.generic is the lightest non-HIP DPS operation
// available in this test. The production pipeline lowers linalg before this
// pass, but the isolated pass deliberately selects by
// DestinationStyleOpInterface rather than by dialect or operation name.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @non_hip_dps_input_promoted
// CHECK-SAME:    (%[[SRC:.*]]: memref<2x4xf32>,
// CHECK-SAME:     %[[OUT:.*]]: memref<2x2xf32>)
// CHECK:         %[[SV:.*]] = memref.subview %[[SRC]]
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<2x2xf32>
// CHECK:         memref.copy %[[SV]], %[[TMP]]
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[TMP]] : memref<2x2xf32>)
// CHECK-SAME:      outs(%[[OUT]] : memref<2x2xf32>)
// CHECK:         memref.dealloc %[[TMP]]
// CHECK:         return
func.func @non_hip_dps_input_promoted(
    %src: memref<2x4xf32>,
    %out: memref<2x2xf32>) {
  %sv = memref.subview %src[0, 2][2, 2][1, 1]
      : memref<2x4xf32>
        to memref<2x2xf32, strided<[4, 1], offset: 2>>
  linalg.generic {
      indexing_maps = [
        affine_map<(d0, d1) -> (d0, d1)>,
        affine_map<(d0, d1) -> (d0, d1)>
      ],
      iterator_types = ["parallel", "parallel"]
    }
    ins(%sv : memref<2x2xf32, strided<[4, 1], offset: 2>>)
    outs(%out : memref<2x2xf32>) {
  ^bb0(%in: f32, %unused: f32):
    linalg.yield %in : f32
  }
  return
}

// ----------------------------------------------------------------------------
// hip.concat with only strided inputs: promoting them would launch one copy
// per input plus the concat, so each input is copied straight into its slot of
// the output instead.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @concat_strided_inputs_split
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[A:[^:]*]]: memref<64x64x1xf32, strided<[128, 2, 1]>>,
// CHECK-SAME:     %[[B:[^:]*]]: memref<64x64x1xf32, strided<[128, 2, 1], offset: 1>>,
// CHECK-SAME:     %[[OUT:[^:]*]]: memref<64x64x2xf32>)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[SA:.*]] = memref.subview %[[OUT]][0, 0, 0] [64, 64, 1] [1, 1, 1]
// CHECK:         memref.copy %[[A]], %[[SA]]
// CHECK:         %[[SB:.*]] = memref.subview %[[OUT]][0, 0, 1] [64, 64, 1] [1, 1, 1]
// CHECK:         memref.copy %[[B]], %[[SB]]
// CHECK-NOT:     hip.concat
// CHECK:         return
func.func @concat_strided_inputs_split(
    %ctx: !hip.context,
    %a: memref<64x64x1xf32, strided<[128, 2, 1]>>,
    %b: memref<64x64x1xf32, strided<[128, 2, 1], offset: 1>>,
    %out: memref<64x64x2xf32>) {
  hip.concat(%ctx)
    ins(%a, %b : memref<64x64x1xf32, strided<[128, 2, 1]>>,
                 memref<64x64x1xf32, strided<[128, 2, 1], offset: 1>>)
    outs(%out : memref<64x64x2xf32>) {axis = 2 : i64}
  return
}

// ----------------------------------------------------------------------------
// hip.concat reads a contiguous view through its descriptor offset, so a
// view that only carries an offset is not promoted.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @concat_contiguous_offset_input_kept
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[A:[^:]*]]: memref<8x2x3xf32, strided<[6, 3, 1], offset: 48>>,
// CHECK-SAME:     %[[B:[^:]*]]: memref<8x2x5xf32>,
// CHECK-SAME:     %[[OUT:[^:]*]]: memref<8x2x8xf32>)
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.concat(%[[CTX]]) ins(%[[A]], %[[B]]
// CHECK-NOT:     memref.dealloc
func.func @concat_contiguous_offset_input_kept(
    %ctx: !hip.context,
    %a: memref<8x2x3xf32, strided<[6, 3, 1], offset: 48>>,
    %b: memref<8x2x5xf32>,
    %out: memref<8x2x8xf32>) {
  hip.concat(%ctx)
    ins(%a, %b : memref<8x2x3xf32, strided<[6, 3, 1], offset: 48>>,
                 memref<8x2x5xf32>)
    outs(%out : memref<8x2x8xf32>) {axis = 2 : i64}
  return
}

// ----------------------------------------------------------------------------
// hip.concat with one strided input among four: a single promotion copy plus
// the concat launches fewer kernels than four slot copies, so only that input
// is promoted.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @concat_one_strided_input_promoted
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[A:[^:]*]]: memref<4x3xf32, strided<[6, 1]>>,
// CHECK-SAME:     %[[B:[^:]*]]: memref<4x3xf32>,
// CHECK-SAME:     %[[C:[^:]*]]: memref<4x3xf32>,
// CHECK-SAME:     %[[D:[^:]*]]: memref<4x3xf32>,
// CHECK-SAME:     %[[OUT:[^:]*]]: memref<4x12xf32>)
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<4x3xf32>
// CHECK:         memref.copy %[[A]], %[[TMP]]
// CHECK-NOT:     memref.alloc
// CHECK:         hip.concat(%[[CTX]]) ins(%[[TMP]], %[[B]], %[[C]], %[[D]]
// CHECK:         memref.dealloc %[[TMP]]
func.func @concat_one_strided_input_promoted(
    %ctx: !hip.context,
    %a: memref<4x3xf32, strided<[6, 1]>>,
    %b: memref<4x3xf32>,
    %c: memref<4x3xf32>,
    %d: memref<4x3xf32>,
    %out: memref<4x12xf32>) {
  hip.concat(%ctx)
    ins(%a, %b, %c, %d : memref<4x3xf32, strided<[6, 1]>>, memref<4x3xf32>,
                         memref<4x3xf32>, memref<4x3xf32>)
    outs(%out : memref<4x12xf32>) {axis = 1 : i64}
  return
}

// ----------------------------------------------------------------------------
// hip.concat with 17 inputs and 15 strided ones. The concat kernel launches once
// per 16 inputs, so a promoted concat pays two launches. Promoting the 15 strided
// inputs costs 17 launches, which is no cheaper than one slot copy per input, so
// the concat is split into 17 copies.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @concat_17_inputs_split
// CHECK-NOT:     memref.alloc
// CHECK-COUNT-17: memref.copy
// CHECK-NOT:     hip.concat
func.func @concat_17_inputs_split(%ctx: !hip.context, %a0: memref<2x1xf32, strided<[2, 1]>>, %a1: memref<2x1xf32, strided<[2, 1]>>, %a2: memref<2x1xf32, strided<[2, 1]>>, %a3: memref<2x1xf32, strided<[2, 1]>>, %a4: memref<2x1xf32, strided<[2, 1]>>, %a5: memref<2x1xf32, strided<[2, 1]>>, %a6: memref<2x1xf32, strided<[2, 1]>>, %a7: memref<2x1xf32, strided<[2, 1]>>, %a8: memref<2x1xf32, strided<[2, 1]>>, %a9: memref<2x1xf32, strided<[2, 1]>>, %a10: memref<2x1xf32, strided<[2, 1]>>, %a11: memref<2x1xf32, strided<[2, 1]>>, %a12: memref<2x1xf32, strided<[2, 1]>>, %a13: memref<2x1xf32, strided<[2, 1]>>, %a14: memref<2x1xf32, strided<[2, 1]>>, %a15: memref<2x1xf32>, %a16: memref<2x1xf32>, %out: memref<2x17xf32>) {
  hip.concat(%ctx)
    ins(%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %a8, %a9, %a10, %a11, %a12, %a13, %a14, %a15, %a16 : memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32, strided<[2, 1]>>, memref<2x1xf32>, memref<2x1xf32>)
    outs(%out : memref<2x17xf32>) {axis = 1 : i64}
  return
}

// ----------------------------------------------------------------------------
// hip.winograd_conv reads its residual through pointer + offset, so a
// residual that only carries an offset (a packed concat slot) is not promoted.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @winograd_contiguous_offset_residual_kept
// CHECK-SAME:    (%[[CTX:[^:]*]]: !hip.context,
// CHECK-SAME:     %[[X:[^:]*]]: memref<1x8x4x4xf16>,
// CHECK-SAME:     %[[R:[^:]*]]: memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>,
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.winograd_conv(%[[CTX]]) ins(%[[X]],
// CHECK-SAME:      residual(%[[R]] :
// CHECK-NOT:     memref.dealloc
func.func @winograd_contiguous_offset_residual_kept(
    %ctx: !hip.context,
    %x: memref<1x8x4x4xf16>,
    %r: memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>,
    %w: memref<8x8x3x3xf16>,
    %b: memref<8xf16>,
    %out: memref<1x8x4x4xf16>) {
  hip.winograd_conv(%ctx)
    ins(%x, %w, %b : memref<1x8x4x4xf16>, memref<8x8x3x3xf16>, memref<8xf16>)
    residual(%r : memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>)
    outs(%out : memref<1x8x4x4xf16>)
  return
}

// ----------------------------------------------------------------------------
// conv(x) + x: the input and the residual are one value, a contiguous view
// with an offset. The input is read from the aligned pointer alone, so it is
// promoted: hip.contiguous_alias folds the offset into that pointer when the
// view is dense at runtime, and a copy covers the other case. The residual
// operand keeps the view.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @winograd_input_is_residual_input_promoted
// CHECK-SAME:    (%[[CTX:[^:]*]]: !hip.context,
// CHECK:         %[[X:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x8x4x4xf16>
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[X]]
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy %[[X]], %[[TMP]]
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[X]]
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]], %[[ALIAS]], %[[TMP]]
// CHECK-NOT:     memref.alloc
// CHECK:         hip.winograd_conv(%[[CTX]]) ins(%[[IN]],
// CHECK-SAME:      residual(%[[X]] :
// CHECK:         memref.dealloc %[[TMP]]
// CHECK-NOT:     memref.dealloc
func.func @winograd_input_is_residual_input_promoted(
    %ctx: !hip.context,
    %w: memref<8x8x3x3xf16>,
    %b: memref<8xf16>,
    %out: memref<1x8x4x4xf16>) {
  %src = memref.alloc() : memref<2x8x4x4xf16>
  %x = memref.subview %src[1, 0, 0, 0][1, 8, 4, 4][1, 1, 1, 1]
      : memref<2x8x4x4xf16>
        to memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>
  hip.winograd_conv(%ctx)
    ins(%x, %w, %b : memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>,
                     memref<8x8x3x3xf16>, memref<8xf16>)
    residual(%x : memref<1x8x4x4xf16, strided<[128, 16, 4, 1], offset: 128>>)
    outs(%out : memref<1x8x4x4xf16>)
  return
}

// ----------------------------------------------------------------------------
// hip.gated_delta_net reads f16 decay and beta through offset pointers and one
// token stride, so the halves of one f16 gate projection are read in place.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @gated_delta_net_gate_views_untouched
// CHECK-NOT:     memref.alloc
// CHECK-NOT:     memref.copy
// CHECK:         hip.gated_delta_net
// CHECK-SAME:      memref<1x1x48xf16, strided<[96, 96, 1]>>, memref<1x1x48xf16, strided<[96, 96, 1], offset: 48>>
// CHECK:         return
func.func @gated_delta_net_gate_views_untouched(
    %ctx: !hip.context,
    %qkv: memref<1x1x10240xf16>,
    %gates: memref<1x1x96xf16>,
    %state: memref<1x48x128x128xf32>,
    %a_log: memref<48xf32>,
    %dt_bias: memref<48xf32>,
    %out: memref<1x1x48x128xf16>,
    %final: memref<1x48x128x128xf32>) {
  %decay = memref.subview %gates[0, 0, 0][1, 1, 48][1, 1, 1]
      : memref<1x1x96xf16> to memref<1x1x48xf16, strided<[96, 96, 1]>>
  %beta = memref.subview %gates[0, 0, 48][1, 1, 48][1, 1, 1]
      : memref<1x1x96xf16>
        to memref<1x1x48xf16, strided<[96, 96, 1], offset: 48>>
  hip.gated_delta_net(%ctx)
      ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
          memref<1x1x10240xf16>, memref<1x1x48xf16, strided<[96, 96, 1]>>,
          memref<1x1x48xf16, strided<[96, 96, 1], offset: 48>>,
          memref<1x48x128x128xf32>, memref<48xf32>, memref<48xf32>)
      outs(%out, %final : memref<1x1x48x128xf16>, memref<1x48x128x128xf32>)
      {scale = 0.0 : f32}
  return
}

// Dynamic batch and sequence: the views keep the full extent of both.
// CHECK-LABEL: func.func @gated_delta_net_dynamic_gate_views_untouched
// CHECK-NOT:     memref.copy
// CHECK:         hip.gated_delta_net
func.func @gated_delta_net_dynamic_gate_views_untouched(
    %ctx: !hip.context,
    %qkv: memref<?x?x10240xf16>,
    %gates: memref<?x?x96xf16>,
    %state: memref<?x48x128x128xf32>,
    %a_log: memref<48xf32>,
    %dt_bias: memref<48xf32>,
    %out: memref<?x?x48x128xf16>,
    %final: memref<?x48x128x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = memref.dim %gates, %c0 : memref<?x?x96xf16>
  %l = memref.dim %gates, %c1 : memref<?x?x96xf16>
  %decay = memref.subview %gates[0, 0, 0][%b, %l, 48][1, 1, 1]
      : memref<?x?x96xf16> to memref<?x?x48xf16, strided<[?, 96, 1]>>
  %beta = memref.subview %gates[0, 0, 48][%b, %l, 48][1, 1, 1]
      : memref<?x?x96xf16> to memref<?x?x48xf16, strided<[?, 96, 1], offset: 48>>
  hip.gated_delta_net(%ctx)
      ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
          memref<?x?x10240xf16>, memref<?x?x48xf16, strided<[?, 96, 1]>>,
          memref<?x?x48xf16, strided<[?, 96, 1], offset: 48>>,
          memref<?x48x128x128xf32>, memref<48xf32>, memref<48xf32>)
      outs(%out, %final : memref<?x?x48x128xf16>, memref<?x48x128x128xf32>)
      {scale = 0.0 : f32}
  return
}

// A view that drops tokens has a batch stride the runtime cannot derive, so
// both gates are copied.
// CHECK-LABEL: func.func @gated_delta_net_partial_gate_views_promoted
// CHECK-COUNT-2: memref.copy
// CHECK:         hip.gated_delta_net
func.func @gated_delta_net_partial_gate_views_promoted(
    %ctx: !hip.context,
    %qkv: memref<2x3x10240xf16>,
    %gates: memref<2x4x96xf16>,
    %state: memref<2x48x128x128xf32>,
    %a_log: memref<48xf32>,
    %dt_bias: memref<48xf32>,
    %out: memref<2x3x48x128xf16>,
    %final: memref<2x48x128x128xf32>) {
  %decay = memref.subview %gates[0, 0, 0][2, 3, 48][1, 1, 1]
      : memref<2x4x96xf16> to memref<2x3x48xf16, strided<[384, 96, 1]>>
  %beta = memref.subview %gates[0, 0, 48][2, 3, 48][1, 1, 1]
      : memref<2x4x96xf16>
        to memref<2x3x48xf16, strided<[384, 96, 1], offset: 48>>
  hip.gated_delta_net(%ctx)
      ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
          memref<2x3x10240xf16>, memref<2x3x48xf16, strided<[384, 96, 1]>>,
          memref<2x3x48xf16, strided<[384, 96, 1], offset: 48>>,
          memref<2x48x128x128xf32>, memref<48xf32>, memref<48xf32>)
      outs(%out, %final : memref<2x3x48x128xf16>, memref<2x48x128x128xf32>)
      {scale = 0.0 : f32}
  return
}

// The sequence extent comes from the alloc's size operand, so the views keep
// the whole buffer and are read in place.
// CHECK-LABEL: func.func @gated_delta_net_alloc_gate_views_untouched
// CHECK-NOT:     memref.copy
// CHECK:         hip.gated_delta_net
func.func @gated_delta_net_alloc_gate_views_untouched(
    %ctx: !hip.context, %l: index,
    %qkv: memref<1x?x10240xf16>,
    %state: memref<1x48x128x128xf32>,
    %a_log: memref<48xf32>,
    %dt_bias: memref<48xf32>,
    %out: memref<1x?x48x128xf16>,
    %final: memref<1x48x128x128xf32>) {
  %gates = memref.alloc(%l) : memref<1x?x96xf16>
  %decay = memref.subview %gates[0, 0, 0][1, %l, 48][1, 1, 1]
      : memref<1x?x96xf16> to memref<1x?x48xf16, strided<[?, 96, 1]>>
  %beta = memref.subview %gates[0, 0, 48][1, %l, 48][1, 1, 1]
      : memref<1x?x96xf16> to memref<1x?x48xf16, strided<[?, 96, 1], offset: 48>>
  hip.gated_delta_net(%ctx)
      ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
          memref<1x?x10240xf16>, memref<1x?x48xf16, strided<[?, 96, 1]>>,
          memref<1x?x48xf16, strided<[?, 96, 1], offset: 48>>,
          memref<1x48x128x128xf32>, memref<48xf32>, memref<48xf32>)
      outs(%out, %final : memref<1x?x48x128xf16>, memref<1x48x128x128xf32>)
      {scale = 0.0 : f32}
  memref.dealloc %gates : memref<1x?x96xf16>
  return
}

// A runtime size over a static dimension of the alloc has no size operand to
// compare against, so both gates are copied.
// CHECK-LABEL: func.func @gated_delta_net_static_alloc_runtime_size_promoted
// CHECK-COUNT-2: memref.copy
// CHECK:         hip.gated_delta_net
func.func @gated_delta_net_static_alloc_runtime_size_promoted(
    %ctx: !hip.context, %n: index,
    %qkv: memref<1x?x10240xf16>,
    %state: memref<1x48x128x128xf32>,
    %a_log: memref<48xf32>,
    %dt_bias: memref<48xf32>,
    %out: memref<1x?x48x128xf16>,
    %final: memref<1x48x128x128xf32>) {
  %gates = memref.alloc() : memref<1x4x96xf16>
  %decay = memref.subview %gates[0, 0, 0][1, %n, 48][1, 1, 1]
      : memref<1x4x96xf16> to memref<1x?x48xf16, strided<[384, 96, 1]>>
  %beta = memref.subview %gates[0, 0, 48][1, %n, 48][1, 1, 1]
      : memref<1x4x96xf16> to memref<1x?x48xf16, strided<[384, 96, 1], offset: 48>>
  hip.gated_delta_net(%ctx)
      ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
          memref<1x?x10240xf16>, memref<1x?x48xf16, strided<[384, 96, 1]>>,
          memref<1x?x48xf16, strided<[384, 96, 1], offset: 48>>,
          memref<1x48x128x128xf32>, memref<48xf32>, memref<48xf32>)
      outs(%out, %final : memref<1x?x48x128xf16>, memref<1x48x128x128xf32>)
      {scale = 0.0 : f32}
  memref.dealloc %gates : memref<1x4x96xf16>
  return
}

// ----------------------------------------------------------------------------
// hip.ssm_scan reads x, B and C at their sequence and token strides: the
// columns of one packed row ([x | B | C] a token, 96 values) are read in
// place. dt, a column of a wider row, is still copied.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @ssm_scan_packed_columns_in_place
// CHECK:         memref.copy {{.*}} : memref<1x1x5x4xf32, strided<[100, 100, 20, 1], offset: 16>> to memref<1x1x5x4xf32>
// CHECK-NOT:     memref.copy
// CHECK:         hip.ssm_scan
func.func @ssm_scan_packed_columns_in_place(
    %ctx: !hip.context, %s: memref<1x4x8x16xf32>,
    %x: memref<1x5x4x8xf32, strided<[480, 96, 8, 1]>>,
    %dt: memref<1x1x5x4xf32, strided<[100, 100, 20, 1], offset: 16>>,
    %a: memref<1x1x4x1xf32>,
    %b: memref<1x5x2x16xf32, strided<[480, 96, 16, 1], offset: 32>>,
    %c: memref<1x5x2x16xf32, strided<[480, 96, 16, 1], offset: 64>>,
    %ids: memref<1x1x1x1xi32>, %out: memref<1x1x1x672xf32>) {
  hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : memref<1x4x8x16xf32>, memref<1x5x4x8xf32, strided<[480, 96, 8, 1]>>,
        memref<1x1x5x4xf32, strided<[100, 100, 20, 1], offset: 16>>,
        memref<1x1x4x1xf32>,
        memref<1x5x2x16xf32, strided<[480, 96, 16, 1], offset: 32>>,
        memref<1x5x2x16xf32, strided<[480, 96, 16, 1], offset: 64>>,
        memref<1x1x1x1xi32>)
    outs(%out : memref<1x1x1x672xf32>)
  return
}

// x whose values are strided within a token is copied.
// CHECK-LABEL: func.func @ssm_scan_strided_values_promoted
// CHECK:         memref.copy {{.*}} : memref<1x5x4x8xf32, strided<[960, 192, 16, 2]>> to memref<1x5x4x8xf32>
// CHECK-NOT:     memref.copy
// CHECK:         hip.ssm_scan
func.func @ssm_scan_strided_values_promoted(
    %ctx: !hip.context, %s: memref<1x4x8x16xf32>,
    %x: memref<1x5x4x8xf32, strided<[960, 192, 16, 2]>>,
    %dt: memref<1x1x5x4xf32>, %a: memref<1x1x4x1xf32>,
    %b: memref<1x5x2x16xf32>, %c: memref<1x5x2x16xf32>,
    %ids: memref<1x1x1x1xi32>, %out: memref<1x1x1x672xf32>) {
  hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : memref<1x4x8x16xf32>, memref<1x5x4x8xf32, strided<[960, 192, 16, 2]>>,
        memref<1x1x5x4xf32>, memref<1x1x4x1xf32>, memref<1x5x2x16xf32>,
        memref<1x5x2x16xf32>, memref<1x1x1x1xi32>)
    outs(%out : memref<1x1x1x672xf32>)
  return
}

// ----------------------------------------------------------------------------
// Negative: when the consumer writes to a view aliasing the strided input,
// in-place elision is unsafe and an unconditional copy must be retained.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @alias_output_keeps_unconditional_copy
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK-SAME:     %[[BUF:.*]]: memref<2x128x1024xf16>)
// CHECK:         %[[IN:.*]] = memref.subview %[[BUF]]
// CHECK:         %[[OUT:.*]] = memref.subview %[[BUF]]
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x128x1024xf16>
// CHECK-NOT:     hip.is_contiguous
// CHECK-NOT:     hip.contiguous_alias
// CHECK:         memref.copy %[[IN]], %[[TMP]]
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[TMP]] : memref<1x128x1024xf16>) outs(%[[OUT]]
// CHECK:         memref.dealloc %[[TMP]]
func.func @alias_output_keeps_unconditional_copy(
    %ctx: !hip.context,
    %buf: memref<2x128x1024xf16>) {
  %in = memref.subview %buf[1, 0, 0][1, 128, 1024][1, 1, 1]
      : memref<2x128x1024xf16>
        to memref<1x128x1024xf16, strided<[131072, 1024, 1], offset: 131072>>
  %out = memref.subview %buf[0, 0, 0][1, 128, 1024][1, 1, 1]
      : memref<2x128x1024xf16> to memref<1x128x1024xf16>
  hip.sigmoid(%ctx)
    ins(%in : memref<1x128x1024xf16, strided<[131072, 1024, 1], offset: 131072>>)
    outs(%out : memref<1x128x1024xf16>)
  return
}

// ----------------------------------------------------------------------------
// Two function arguments may be bound to one buffer by the caller, so the
// input is copied unconditionally.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @argument_input_and_output_copied
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x8xf16>
// CHECK-NEXT:    memref.copy %[[SV]], %[[TMP]]
// CHECK-NEXT:    hip.sigmoid({{.*}}) ins(%[[TMP]] :
func.func @argument_input_and_output_copied(
    %ctx: !hip.context, %src: memref<2x8xf16>, %out: memref<1x8xf16>) {
  %sv = memref.subview %src[1, 0][1, 8][1, 1]
      : memref<2x8xf16> to memref<1x8xf16, strided<[8, 1], offset: 8>>
  hip.sigmoid(%ctx) ins(%sv : memref<1x8xf16, strided<[8, 1], offset: 8>>)
                    outs(%out : memref<1x8xf16>)
  return
}

// ----------------------------------------------------------------------------
// The caller owns a graph output and may back it with an input's buffer (a
// shared past/present KV cache), so an argument is still copied.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @argument_input_graph_output_copied
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x8xf16>
// CHECK-NEXT:    memref.copy %[[SV]], %[[TMP]]
// CHECK-NEXT:    hip.sigmoid({{.*}}) ins(%[[TMP]] :
func.func @argument_input_graph_output_copied(
    %ctx: !hip.context, %src: memref<2x8xf16>) {
  %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<1x8xf16>
  %sv = memref.subview %src[1, 0][1, 8][1, 1]
      : memref<2x8xf16> to memref<1x8xf16, strided<[8, 1], offset: 8>>
  hip.sigmoid(%ctx) ins(%sv : memref<1x8xf16, strided<[8, 1], offset: 8>>)
                    outs(%out : memref<1x8xf16>)
  return
}

// ----------------------------------------------------------------------------
// A local allocation cannot be the caller's output buffer: read in place.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @local_input_graph_output_in_place
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous
// CHECK:         %[[IN:.*]] = arith.select %[[DENSE]]
// CHECK:         hip.sigmoid({{.*}}) ins(%[[IN]] :
func.func @local_input_graph_output_in_place(%ctx: !hip.context) {
  %src = memref.alloc() : memref<2x8xf16>
  %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<1x8xf16>
  %sv = memref.subview %src[1, 0][1, 8][1, 1]
      : memref<2x8xf16> to memref<1x8xf16, strided<[8, 1], offset: 8>>
  hip.sigmoid(%ctx) ins(%sv : memref<1x8xf16, strided<[8, 1], offset: 8>>)
                    outs(%out : memref<1x8xf16>)
  return
}

// ----------------------------------------------------------------------------
// A region result may forward any buffer, here the output itself, so its
// origin is unknown and the input is copied.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @unknown_origin_input_copied
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<1x8xf16>
// CHECK-NEXT:    memref.copy %[[SV]], %[[TMP]]
// CHECK-NEXT:    hip.sigmoid({{.*}}) ins(%[[TMP]] :
func.func @unknown_origin_input_copied(
    %ctx: !hip.context, %cond: i1, %other: memref<2x8xf16>) {
  %buf = memref.alloc() : memref<2x8xf16>
  %src = scf.if %cond -> (memref<2x8xf16>) {
    scf.yield %buf : memref<2x8xf16>
  } else {
    scf.yield %other : memref<2x8xf16>
  }
  %sv = memref.subview %src[1, 0][1, 8][1, 1]
      : memref<2x8xf16> to memref<1x8xf16, strided<[8, 1], offset: 8>>
  %out = memref.subview %buf[0, 0][1, 8][1, 1]
      : memref<2x8xf16> to memref<1x8xf16, strided<[8, 1]>>
  hip.sigmoid(%ctx) ins(%sv : memref<1x8xf16, strided<[8, 1], offset: 8>>)
                    outs(%out : memref<1x8xf16, strided<[8, 1]>>)
  return
}

// ----------------------------------------------------------------------------
// One part of a packed attention operand whose pack axis is in front (see
// hip-unpack-attention-inputs) is one packed block at any batch and sequence
// length. The copy runs only when hip.is_contiguous fails, so the attention
// reads the part in place.
// ----------------------------------------------------------------------------
// CHECK-LABEL: func.func @attention_reads_packed_part_in_place
// CHECK:         %[[SV:.*]] = memref.subview
// CHECK:         %[[TMP:.*]] = memref.alloc({{.*}}) : memref<?x?x320xf16>
// CHECK:         %[[DENSE:.*]] = hip.is_contiguous %[[SV]] {alignment = 16 : i64}
// CHECK:         scf.if
// CHECK-NEXT:      memref.copy %[[SV]], %[[TMP]]
// CHECK-NEXT:    }
// CHECK-NOT:     memref.copy
// CHECK:         %[[ALIAS:.*]] = hip.contiguous_alias %[[SV]]
// CHECK:         %[[V:.*]] = arith.select %[[DENSE]], %[[ALIAS]], %[[TMP]] : memref<?x?x320xf16>
// CHECK:         hip.multi_head_attention({{.*}}) ins(%{{.*}}, %{{.*}}, %[[V]] :
func.func @attention_reads_packed_part_in_place(
    %ctx: !hip.context,
    %q: memref<?x?x320xf16>,
    %k: memref<?x?x320xf16>,
    %out: memref<?x?x320xf16>,
    %b: index,
    %s: index) {
  %kv = memref.alloc(%b, %s) : memref<2x?x?x320xf16>
  %v = memref.subview %kv[1, 0, 0, 0][1, %b, %s, 320][1, 1, 1, 1]
      : memref<2x?x?x320xf16>
        to memref<?x?x320xf16, strided<[?, 320, 1], offset: ?>>
  hip.multi_head_attention(%ctx)
    ins(%q, %k, %v : memref<?x?x320xf16>, memref<?x?x320xf16>,
                     memref<?x?x320xf16, strided<[?, 320, 1], offset: ?>>)
    outs(%out : memref<?x?x320xf16>)
    {num_heads = 8 : i64, mask_filter_value = -1.000000e+04 : f32,
     scale = 0.000000e+00 : f32, unidirectional = 0 : i64}
  return
}
