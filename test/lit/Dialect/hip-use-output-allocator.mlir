// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// FileCheck tests for --hip-use-output-allocator.
//
// Verifies that the pass rewrites graph-output memref.alloc ops (values
// returned by func.return) into hip.alloc_output, reusing the alloc's dynamic
// sizes and setting out_idx to the return position, while leaving intermediates,
// private helpers, and context-less functions untouched. A passthrough output
// is copied into a hip.alloc_output so the EP output allocator still runs.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --hip-use-output-allocator %s 2>&1 | FileCheck %s

// --- Dynamic-shape output: replaced, reusing the alloc's %M, %N. ---
// CHECK-LABEL: func.func @dynamic_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[M:.*]]: index, %[[N:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[M]], %[[N]]) {out_idx = 0 : i64} : memref<?x?xf16>
// CHECK:         return %[[OUT]]
func.func @dynamic_output(%ctx: !hip.context, %M: index, %N: index) -> memref<?x?xf16> {
  %out = memref.alloc(%M, %N) : memref<?x?xf16>
  return %out : memref<?x?xf16>
}

// --- Intermediate alloc (not returned) stays a memref.alloc; only the
//     returned output is rewritten. ---
// CHECK-LABEL: func.func @intermediate_stays
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[M:.*]]: index, %[[N:.*]]: index)
// CHECK:         %[[T:.*]] = memref.alloc(%[[M]], %[[N]]) : memref<?x?xf16>
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[M]], %[[N]]) {out_idx = 0 : i64} : memref<?x?xf16>
// CHECK:         memref.copy %[[T]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @intermediate_stays(%ctx: !hip.context, %M: index, %N: index) -> memref<?x?xf16> {
  %t = memref.alloc(%M, %N) : memref<?x?xf16>
  %out = memref.alloc(%M, %N) : memref<?x?xf16>
  memref.copy %t, %out : memref<?x?xf16> to memref<?x?xf16>
  return %out : memref<?x?xf16>
}

// --- Two outputs get out_idx 0 and 1 by return position. ---
// CHECK-LABEL: func.func @two_outputs
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[M:.*]]: index)
// CHECK:         hip.alloc_output(%[[CTX]], %[[M]]) {out_idx = 0 : i64} : memref<?xf16>
// CHECK:         hip.alloc_output(%[[CTX]]) {out_idx = 1 : i64} : memref<4xf16>
func.func @two_outputs(%ctx: !hip.context, %M: index) -> (memref<?xf16>, memref<4xf16>) {
  %a = memref.alloc(%M) : memref<?xf16>
  %b = memref.alloc() : memref<4xf16>
  return %a, %b : memref<?xf16>, memref<4xf16>
}

// --- Static-shape output: no dynamic-size operands. ---
// CHECK-LABEL: func.func @static_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<4x8xf16>
func.func @static_output(%ctx: !hip.context) -> memref<4x8xf16> {
  %out = memref.alloc() : memref<4x8xf16>
  return %out : memref<4x8xf16>
}

// --- Passthrough output (return a memref block-arg): allocate an EP-owned
//     buffer and copy the input into it. The output allocator callback only
//     runs for hip.alloc_output, so returning the input itself leaves the
//     output unallocated. ---
// CHECK-LABEL: func.func @passthrough
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[X:.*]]: memref<?xf16>)
// CHECK:         %[[DIM:.*]] = memref.dim %[[X]], %c0
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[DIM]]) {out_idx = 0 : i64} : memref<?xf16>
// CHECK:         memref.copy %[[X]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @passthrough(%ctx: !hip.context, %x: memref<?xf16>) -> memref<?xf16> {
  return %x : memref<?xf16>
}

// --- No !hip.context arg 0: function left alone (alloc stays). ---
// CHECK-LABEL: func.func @no_context
// CHECK-NOT:     hip.alloc_output
// CHECK:         memref.alloc
func.func @no_context(%x: index) -> memref<?xf16> {
  %out = memref.alloc(%x) : memref<?xf16>
  return %out : memref<?xf16>
}

// --- Defensive: a returned alloc that also has a dealloc -> dealloc erased
//     (the EP-owned output buffer must never be freed). ---
// CHECK-LABEL: func.func @returned_alloc_with_dealloc
// CHECK-NOT:     memref.dealloc
// CHECK:         hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?xf16>
func.func @returned_alloc_with_dealloc(%ctx: !hip.context, %M: index) -> memref<?xf16> {
  %out = memref.alloc(%M) : memref<?xf16>
  memref.dealloc %out : memref<?xf16>
  return %out : memref<?xf16>
}

// --- Same alloc returned twice: the buffer is requested for its lowest slot
//     only, so slot 1 is copied into its own hip.alloc_output (the runtime
//     rejects an output slot the model never requested). ---
// CHECK-LABEL: func.func @aliased_output
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?xf16>
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 1 : i64} : memref<?xf16>
// CHECK-NEXT:    memref.copy %[[OUT0]], %[[OUT1]]
// CHECK-NOT:     hip.alloc_output
// CHECK:         return %[[OUT0]], %[[OUT1]]
func.func @aliased_output(%ctx: !hip.context, %M: index) -> (memref<?xf16>, memref<?xf16>) {
  %a = memref.alloc(%M) : memref<?xf16>
  return %a, %a : memref<?xf16>, memref<?xf16>
}

// --- Realistic graph with real hip ops (design doc "Add -> MatMul -> Sigmoid").
//     The two intermediates (%t0 = add output, %t1 = matmul output) are NOT
//     returned, so they stay memref.alloc (a later pass pools them). Only the
//     returned sigmoid output is rewritten to hip.alloc_output, reusing the
//     dynamic row count %M and getting out_idx = 0 (its return position). ---
// CHECK-LABEL: func.func @main_graph
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context,
// CHECK:         %[[M:.*]] = memref.dim
// CHECK:         %[[T0:.*]] = memref.alloc(%[[M]]) : memref<?x64xf16>
// CHECK:         hip.add(%[[CTX]]) ins({{.*}}) outs(%[[T0]] : memref<?x64xf16>)
// CHECK:         %[[T1:.*]] = memref.alloc(%[[M]]) : memref<?x64xf16>
// CHECK:         hip.matmul(%[[CTX]]) ins(%[[T0]]{{.*}}) outs(%[[T1]] : memref<?x64xf16>)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[M]]) {out_idx = 0 : i64} : memref<?x64xf16>
// CHECK:         hip.sigmoid(%[[CTX]]) ins(%[[T1]] : memref<?x64xf16>) outs(%[[OUT]] : memref<?x64xf16>)
// CHECK:         return %[[OUT]]
func.func @main_graph(%ctx: !hip.context,
                      %input: memref<?x64xf16>,
                      %bias: memref<?x64xf16>,
                      %w: memref<64x64xf16>) -> memref<?x64xf16> {
  %c0 = arith.constant 0 : index
  %M = memref.dim %input, %c0 : memref<?x64xf16>
  %t0 = memref.alloc(%M) : memref<?x64xf16>
  hip.add(%ctx) ins(%input, %bias : memref<?x64xf16>, memref<?x64xf16>)
               outs(%t0 : memref<?x64xf16>)
  %t1 = memref.alloc(%M) : memref<?x64xf16>
  hip.matmul(%ctx) ins(%t0, %w : memref<?x64xf16>, memref<64x64xf16>)
                  outs(%t1 : memref<?x64xf16>)
  %out = memref.alloc(%M) : memref<?x64xf16>
  hip.sigmoid(%ctx) ins(%t1 : memref<?x64xf16>) outs(%out : memref<?x64xf16>)
  return %out : memref<?x64xf16>
}

// --- Private function (e.g. an outlined onnx.Loop body): carries !hip.context
//     arg 0 and returns a memref.alloc, but is NOT a public graph entry, so the
//     pass leaves it untouched (its output is DLL-internal, never an EP output).
//     Proves cross-function isolation: publics above are rewritten, this is not. ---
// CHECK-LABEL: func.func private @loop_body
// CHECK-NOT:     hip.alloc_output
// CHECK:         memref.alloc
func.func private @loop_body(%ctx: !hip.context, %M: index) -> memref<?xf16> {
  %out = memref.alloc(%M) : memref<?xf16>
  return %out : memref<?xf16>
}

// --- Public-only guard fires BEFORE dealloc erasure: a PRIVATE function keeps
//     its memref.dealloc (contrast @returned_alloc_with_dealloc, public, where
//     the dealloc IS erased). ---
// CHECK-LABEL: func.func private @priv_with_dealloc
// CHECK:         memref.alloc
// CHECK:         memref.dealloc
// CHECK-NOT:     hip.alloc_output
func.func private @priv_with_dealloc(%ctx: !hip.context, %M: index) -> memref<?xf16> {
  %out = memref.alloc(%M) : memref<?xf16>
  memref.dealloc %out : memref<?xf16>
  return %out : memref<?xf16>
}

// --- Output returned through a shape-adjusting memref.cast: the alloc still
//     becomes hip.alloc_output (reusing its own %M dynamic size + static dims),
//     the cast is left in place feeding the return, and out_idx is the cast's
//     return position. Models the matmul-output buffer whose middle dim is
//     statically known in-graph (memref<?x256x2560>) but declared dynamic in
//     the ONNX output type (memref<?x?x2560>). ---
// CHECK-LABEL: func.func @cast_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[M:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[M]]) {out_idx = 0 : i64} : memref<?x256x2560xf16>
// CHECK:         %[[C:.*]] = memref.cast %[[OUT]] : memref<?x256x2560xf16> to memref<?x?x2560xf16>
// CHECK:         return %[[C]]
func.func @cast_output(%ctx: !hip.context, %M: index) -> memref<?x?x2560xf16> {
  %out = memref.alloc(%M) : memref<?x256x2560xf16>
  %c = memref.cast %out : memref<?x256x2560xf16> to memref<?x?x2560xf16>
  return %c : memref<?x?x2560xf16>
}

// --- out_idx follows func.return POSITION, not definition order. %a is defined
//     first but returned at index 1; %b is defined second but returned at index
//     0. Each hip.alloc_output is emitted at its alloc's original site, so the
//     dynamic one (%a, out_idx 1) prints before the static one (%b, out_idx 0). ---
// CHECK-LABEL: func.func @return_order
// CHECK:         hip.alloc_output(%[[CTX:.*]], %{{.*}}) {out_idx = 1 : i64} : memref<?xf16>
// CHECK:         hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<4xf16>
func.func @return_order(%ctx: !hip.context, %M: index) -> (memref<4xf16>, memref<?xf16>) {
  %a = memref.alloc(%M) : memref<?xf16>
  %b = memref.alloc() : memref<4xf16>
  return %b, %a : memref<4xf16>, memref<?xf16>
}

// --- Output returned through memref.collapse_shape: the alloc still becomes
//     hip.alloc_output, and the collapse_shape stays in place feeding the
//     return. Models a reshaped output such as a rank-4 conv result flattened
//     to rank-2 before the return, so the buffer is owned by the EP rather than
//     pooled. Because the return type (rank 2) is lower-rank than the buffer
//     (rank 4), the pass stamps hipdnn.abi_shape / hipdnn.abi_groups so the
//     later lowering can hand the runtime the external (ONNX ABI) shape instead
//     of the internal rank-4 descriptor. Here abi_groups=[1,3] means external
//     dim0 = internal dim0 and external dim1 = product of internal dims 1..3. ---
// CHECK-LABEL: func.func @collapse_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {hipdnn.abi_groups = array<i64: 1, 3>, hipdnn.abi_shape = array<i64: 1, 200704>, out_idx = 0 : i64} : memref<1x64x56x56xf32>
// CHECK:         %[[C:.*]] = memref.collapse_shape %[[OUT]]
// CHECK:         return %[[C]]
func.func @collapse_output(%ctx: !hip.context) -> memref<1x200704xf32> {
  %x = memref.alloc() : memref<1x64x56x56xf32>
  %out = memref.collapse_shape %x [[0], [1, 2, 3]]
       : memref<1x64x56x56xf32> into memref<1x200704xf32>
  return %out : memref<1x200704xf32>
}

// --- Output returned through memref.expand_shape: rank-increasing view; the
//     pass stamps abi_groups per INTERNAL dim (expand reassociation). ---
// CHECK-LABEL: func.func @expand_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {hipdnn.abi_groups = array<i64: 1, 3>, hipdnn.abi_shape = array<i64: 1, 64, 56, 56>, out_idx = 0 : i64} : memref<1x200704xf32>
// CHECK:         %[[E:.*]] = memref.expand_shape %[[OUT]]
// CHECK:         return %[[E]]
func.func @expand_output(%ctx: !hip.context) -> memref<1x64x56x56xf32> {
  %x = memref.alloc() : memref<1x200704xf32>
  %out = memref.expand_shape %x [[0], [1, 2, 3]]
       output_shape [1, 64, 56, 56]
       : memref<1x200704xf32> into memref<1x64x56x56xf32>
  return %out : memref<1x64x56x56xf32>
}

// --- A single internal dynamic dimension expanded into two external dynamic
//     dimensions cannot be reconstructed from the internal product. Allocate
//     at the returned rank with the exact expand_shape dimensions, then
//     collapse that output buffer back to the rank-2 compute view. This covers
//     a dynamic rank-expanding output [B*S, H] -> [B, S, H]. ---
// CHECK-LABEL: func.func @expand_output_two_dynamic
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[BS:.*]]: index, %[[B:.*]]: index, %[[S:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[B]], %[[S]]) {out_idx = 0 : i64} : memref<?x?x64xf16>
// CHECK:         %[[INTERNAL:.*]] = memref.collapse_shape %[[OUT]] {{\[\[}}0, 1], [2]]
// CHECK-NOT:     memref.cast
// CHECK:         %[[RETURNED:.*]] = memref.expand_shape %[[INTERNAL]] {{\[\[}}0, 1], [2]] output_shape [%[[B]], %[[S]], 64]
// CHECK:         return %[[RETURNED]]
func.func @expand_output_two_dynamic(
    %ctx: !hip.context, %bs: index, %b: index, %s: index)
    -> memref<?x?x64xf16> {
  %x = memref.alloc(%bs) : memref<?x64xf16>
  %out = memref.expand_shape %x [[0, 1], [2]]
       output_shape [%b, %s, 64]
       : memref<?x64xf16> into memref<?x?x64xf16>
  return %out : memref<?x?x64xf16>
}

// --- A cast after expand_shape may erase a static extent from the returned
//     type. The output allocation must use expand_shape's precise result type,
//     whose dynamic dimensions match its output_shape operands. The existing
//     cast remains responsible for adapting that buffer to the function ABI. ---
// CHECK-LABEL: func.func @expand_output_two_dynamic_then_cast
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[BS:.*]]: index, %[[B:.*]]: index, %[[S:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[B]], %[[S]]) {out_idx = 0 : i64} : memref<?x?x64xf16>
// CHECK:         %[[INTERNAL:.*]] = memref.collapse_shape %[[OUT]] {{\[\[}}0, 1], [2]]
// CHECK:         %[[EXPANDED:.*]] = memref.expand_shape %[[INTERNAL]] {{\[\[}}0, 1], [2]] output_shape [%[[B]], %[[S]], 64]
// CHECK:         %[[CAST:.*]] = memref.cast %[[EXPANDED]] : memref<?x?x64xf16> to memref<?x?x?xf16>
// CHECK:         return %[[CAST]]
func.func @expand_output_two_dynamic_then_cast(
    %ctx: !hip.context, %bs: index, %b: index, %s: index)
    -> memref<?x?x?xf16> {
  %x = memref.alloc(%bs) : memref<?x64xf16>
  %expanded = memref.expand_shape %x [[0, 1], [2]]
       output_shape [%b, %s, 64]
       : memref<?x64xf16> into memref<?x?x64xf16>
  %cast = memref.cast %expanded
       : memref<?x?x64xf16> to memref<?x?x?xf16>
  return %cast : memref<?x?x?xf16>
}

// --- A cast before expand_shape may hide the allocation's static extent.
//     Collapse to the expand source type first, then cast back to the exact
//     allocation type required by RAUW. ---
// CHECK-LABEL: func.func @expand_dynamic_source_from_static_alloc
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[A:.*]]: index, %[[B:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[A]], %[[B]]) {out_idx = 0 : i64} : memref<?x?xf32>
// CHECK:         %[[COLLAPSED:.*]] = memref.collapse_shape %[[OUT]] {{\[\[}}0, 1]] : memref<?x?xf32> into memref<?xf32>
// CHECK:         %[[INTERNAL:.*]] = memref.cast %[[COLLAPSED]] : memref<?xf32> to memref<16xf32>
// CHECK:         %[[DYNAMIC:.*]] = memref.cast %[[INTERNAL]] : memref<16xf32> to memref<?xf32>
// CHECK:         %[[EXPANDED:.*]] = memref.expand_shape %[[DYNAMIC]] {{\[\[}}0, 1]] output_shape [%[[A]], %[[B]]]
// CHECK:         %[[RESULT:.*]] = memref.cast %[[EXPANDED]] : memref<?x?xf32> to memref<4x4xf32>
// CHECK:         return %[[RESULT]]
func.func @expand_dynamic_source_from_static_alloc(
    %ctx: !hip.context, %a: index, %b: index) -> memref<4x4xf32> {
  %buffer = memref.alloc() : memref<16xf32>
  %dynamic = memref.cast %buffer : memref<16xf32> to memref<?xf32>
  %expanded = memref.expand_shape %dynamic [[0, 1]]
      output_shape [%a, %b]
      : memref<?xf32> into memref<?x?xf32>
  %result = memref.cast %expanded
      : memref<?x?xf32> to memref<4x4xf32>
  return %result : memref<4x4xf32>
}

// --- The same cast path works when another reassociation group is preserved.
//     Only the split group changes rank; the trailing static extent remains
//     unchanged in the collapsed compute view. ---
// CHECK-LABEL: func.func @expand_dynamic_source_from_static_rank_two_alloc
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[A:.*]]: index, %[[B:.*]]: index)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]], %[[A]], %[[B]]) {out_idx = 0 : i64} : memref<?x?x64xf32>
// CHECK:         %[[COLLAPSED:.*]] = memref.collapse_shape %[[OUT]] {{\[\[}}0, 1], [2]] : memref<?x?x64xf32> into memref<?x64xf32>
// CHECK:         %[[INTERNAL:.*]] = memref.cast %[[COLLAPSED]] : memref<?x64xf32> to memref<16x64xf32>
// CHECK:         %[[DYNAMIC:.*]] = memref.cast %[[INTERNAL]] : memref<16x64xf32> to memref<?x64xf32>
// CHECK:         %[[EXPANDED:.*]] = memref.expand_shape %[[DYNAMIC]] {{\[\[}}0, 1], [2]] output_shape [%[[A]], %[[B]], 64]
// CHECK:         return %[[EXPANDED]]
func.func @expand_dynamic_source_from_static_rank_two_alloc(
    %ctx: !hip.context, %a: index, %b: index) -> memref<?x?x64xf32> {
  %buffer = memref.alloc() : memref<16x64xf32>
  %dynamic = memref.cast %buffer : memref<16x64xf32> to memref<?x64xf32>
  %expanded = memref.expand_shape %dynamic [[0, 1], [2]]
      output_shape [%a, %b, 64]
      : memref<?x64xf32> into memref<?x?x64xf32>
  return %expanded : memref<?x?x64xf32>
}

// --- A chain of view ops (collapse_shape -> cast) before the return: the alloc
//     is still converted, exactly once. Shows that multi-op view chains are
//     followed, not just a single view op. The rank-reducing collapse (rank 2 ->
//     rank 1) is stamped for the lowering: abi_groups=[2] means external dim0 =
//     product of internal dims 0..1 (2*4=8); abi_shape is dynamic because the
//     returned type is memref<?xf32> (the cast erased the static extent). ---
// CHECK-LABEL: func.func @chain_output
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}) {hipdnn.abi_groups = array<i64: 2>, hipdnn.abi_shape = array<i64: {{-?[0-9]+}}>, out_idx = 0 : i64} : memref<2x4xf32>
// CHECK:         %[[COL:.*]] = memref.collapse_shape %[[OUT]]
// CHECK:         %[[CST:.*]] = memref.cast %[[COL]]
// CHECK:         return %[[CST]]
func.func @chain_output(%ctx: !hip.context) -> memref<?xf32> {
  %x = memref.alloc() : memref<2x4xf32>
  %col = memref.collapse_shape %x [[0, 1]]
       : memref<2x4xf32> into memref<8xf32>
  %cast = memref.cast %col : memref<8xf32> to memref<?xf32>
  return %cast : memref<?xf32>
}

// --- A longer 3-op view chain (collapse_shape -> expand_shape -> cast), mixing
//     all three view-op kinds before the return: the root alloc is still
//     converted exactly once, and the whole chain is left in place. Proves the
//     alias analysis follows arbitrary-length chains, not just one or two ops. ---
// CHECK-LABEL: func.func @long_chain_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {hipdnn.abi_groups = array<i64>, hipdnn.abi_shape = array<i64: 8, 8>, out_idx = 0 : i64} : memref<2x4x8xf32>
// CHECK:         %[[COL:.*]] = memref.collapse_shape %[[OUT]]
// CHECK:         %[[EXP:.*]] = memref.expand_shape %[[COL]]
// CHECK:         %[[CST:.*]] = memref.cast %[[EXP]]
// CHECK:         return %[[CST]]
func.func @long_chain_output(%ctx: !hip.context) -> memref<?x8xf32> {
  %x = memref.alloc() : memref<2x4x8xf32>
  %col = memref.collapse_shape %x [[0, 1, 2]]
       : memref<2x4x8xf32> into memref<64xf32>
  %exp = memref.expand_shape %col [[0, 1]] output_shape [8, 8]
       : memref<64xf32> into memref<8x8xf32>
  %cast = memref.cast %exp : memref<8x8xf32> to memref<?x8xf32>
  return %cast : memref<?x8xf32>
}

// --- An even longer 5-op view chain exercising every view-op kind the analysis
//     handles (collapse_shape -> collapse_shape -> expand_shape -> subview ->
//     cast): the root alloc is still converted exactly once and the full chain
//     is preserved. Stresses that the backward alias walk terminates correctly
//     no matter how deep the view chain is. ---
// CHECK-LABEL: func.func @longer_chain_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<2x4x8xf32>
// CHECK:         %[[C1:.*]] = memref.collapse_shape %[[OUT]]
// CHECK:         %[[C2:.*]] = memref.collapse_shape %[[C1]]
// CHECK:         %[[E:.*]] = memref.expand_shape %[[C2]]
// CHECK:         %[[S:.*]] = memref.subview %[[E]]
// CHECK:         %[[CST:.*]] = memref.cast %[[S]]
// CHECK:         return %[[CST]]
func.func @longer_chain_output(%ctx: !hip.context) -> memref<?x8xf32, strided<[8, 1]>> {
  %x = memref.alloc() : memref<2x4x8xf32>
  %c1 = memref.collapse_shape %x [[0, 1], [2]]
      : memref<2x4x8xf32> into memref<8x8xf32>
  %c2 = memref.collapse_shape %c1 [[0, 1]]
      : memref<8x8xf32> into memref<64xf32>
  %e = memref.expand_shape %c2 [[0, 1]] output_shape [8, 8]
     : memref<64xf32> into memref<8x8xf32>
  %s = memref.subview %e[0, 0] [4, 8] [1, 1]
     : memref<8x8xf32> to memref<4x8xf32, strided<[8, 1]>>
  %cast = memref.cast %s
        : memref<4x8xf32, strided<[8, 1]>> to memref<?x8xf32, strided<[8, 1]>>
  return %cast : memref<?x8xf32, strided<[8, 1]>>
}

// --- Output returned through memref.subview: the parent alloc becomes
//     hip.alloc_output; the subview is left in place feeding the return. ---
// CHECK-LABEL: func.func @subview_output
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context)
// CHECK-NOT:     memref.alloc
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<4x8xf32>
// CHECK:         %[[S:.*]] = memref.subview %[[OUT]]
// CHECK:         return %[[S]]
func.func @subview_output(%ctx: !hip.context) -> memref<2x4xf32, strided<[8, 1]>> {
  %x = memref.alloc() : memref<4x8xf32>
  %s = memref.subview %x[0, 0] [2, 4] [1, 1]
     : memref<4x8xf32> to memref<2x4xf32, strided<[8, 1]>>
  return %s : memref<2x4xf32, strided<[8, 1]>>
}

// --- DETR-class expand: internal rank-2 Gemm buffer, graph output rank 3.
//     abi_groups=[2,1]: internal dim0 -> external dims [0,1]; internal dim1 ->
//     external dim [2]. Matches PR #557 logits scenario in abi_shape style.
// CHECK-LABEL: func.func @expand_logits_class
// CHECK:         hip.alloc_output(%{{.*}}) {hipdnn.abi_groups = array<i64: 2, 1>, hipdnn.abi_shape = array<i64: 1, {{-?[0-9]+}}, 92>, out_idx = 0 : i64} : memref<?x92xf16>
func.func @expand_logits_class(%ctx: !hip.context, %n: index) -> memref<1x?x92xf16> {
  %out = memref.alloc(%n) : memref<?x92xf16>
  %ret = memref.expand_shape %out [[0, 1], [2]] output_shape [1, %n, 92]
       : memref<?x92xf16> into memref<1x?x92xf16>
  return %ret : memref<1x?x92xf16>
}

// --- Loop-carried output: the alloc inside the scf.while region runs every
//     iteration and only reaches the return through the loop result, so it
//     stays a memref.alloc. The loop result is copied into one
//     hip.alloc_output after the loop. ---
// CHECK-LABEL: func.func @loop_carried_output
// CHECK:         scf.while
// CHECK-NOT:     hip.alloc_output
// CHECK:         memref.alloc
// CHECK:         scf.condition
// CHECK:       } do {
// CHECK:       }
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?x4xf32>
// CHECK-NEXT:    memref.copy %{{.*}}, %[[OUT]]
// CHECK-NOT:     hip.alloc_output
// CHECK:         return %[[OUT]]
func.func @loop_carried_output(%ctx: !hip.context, %init: memref<?x4xf32>,
                               %n: index) -> memref<?x4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r:2 = scf.while (%i = %c0, %acc = %init)
      : (index, memref<?x4xf32>) -> (index, memref<?x4xf32>) {
    %cond = arith.cmpi slt, %i, %n : index
    %d = memref.dim %acc, %c0 : memref<?x4xf32>
    %copy = memref.alloc(%d) : memref<?x4xf32>
    memref.copy %acc, %copy : memref<?x4xf32> to memref<?x4xf32>
    scf.condition(%cond) %i, %copy : index, memref<?x4xf32>
  } do {
  ^bb0(%j: index, %body: memref<?x4xf32>):
    %next = arith.addi %j, %c1 : index
    scf.yield %next, %body : index, memref<?x4xf32>
  }
  return %r#1 : memref<?x4xf32>
}

// --- Rank-increasing memref.reshape: [?x4] viewed as [?x?x4]. The two
//     dynamic result extents are not known at the allocation, so the compute
//     buffer stays a memref.alloc and the returned view is copied into a
//     rank-3 hip.alloc_output. ---
// CHECK-LABEL: func.func @reshape_rank_increase
// CHECK:         %[[DATA:.*]] = memref.alloc(%{{.*}}) : memref<?x4xf32>
// CHECK:         %[[VIEW:.*]] = memref.reshape %[[DATA]](%{{.*}})
// CHECK:         %[[D0:.*]] = memref.dim %[[VIEW]], %c0
// CHECK:         %[[D1:.*]] = memref.dim %[[VIEW]], %c1
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %[[D0]], %[[D1]]) {out_idx = 0 : i64} : memref<?x?x4xf32>
// CHECK:         memref.copy %[[VIEW]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @reshape_rank_increase(%ctx: !hip.context, %n: index,
                                 %shape: memref<3xi64>) -> memref<?x?x4xf32> {
  %data = memref.alloc(%n) : memref<?x4xf32>
  %ret = memref.reshape %data(%shape)
      : (memref<?x4xf32>, memref<3xi64>) -> memref<?x?x4xf32>
  return %ret : memref<?x?x4xf32>
}

// A dynamic rank reduction needs the extents from the final view.
// CHECK-LABEL: func.func @reshape_dynamic_reduce
// CHECK: %[[DATA:.*]] = memref.alloc(
// CHECK: %[[VIEW:.*]] = memref.reshape %[[DATA]](
// CHECK: %[[ROWS:.*]] = memref.dim %[[VIEW]], %c0
// CHECK: %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %[[ROWS]]) {out_idx = 0 : i64} : memref<?x4xf32>
// CHECK: memref.copy %[[VIEW]], %[[OUT]]
// CHECK: return %[[OUT]]
func.func @reshape_dynamic_reduce(%ctx: !hip.context, %n: index,
                                  %shape: memref<2xi64>) -> memref<?x4xf32> {
  %data = memref.alloc(%n) : memref<?x2x4xf32>
  %ret = memref.reshape %data(%shape)
      : (memref<?x2x4xf32>, memref<2xi64>) -> memref<?x4xf32>
  return %ret : memref<?x4xf32>
}

// A zero product cannot establish that both runtime extents are nonnegative.
// CHECK-LABEL: func.func @reshape_empty_same_rank
// CHECK: %[[OK0:.*]] = arith.cmpi sge,
// CHECK: %[[ACC:.*]] = arith.andi %{{.*}}, %[[OK0]]
// CHECK: %[[OK1:.*]] = arith.cmpi sge,
// CHECK: %[[DIMS:.*]] = arith.andi %[[ACC]], %[[OK1]]
// CHECK: %[[VALID:.*]] = arith.andi %{{.*}}, %[[DIMS]]
// CHECK: cf.assert %[[VALID]]
// CHECK: hip.alloc_output
// CHECK-SAME: hipdnn.abi_shape = array<i64: 0, 4>
// CHECK-NOT: memref.copy
// CHECK: return
func.func @reshape_empty_same_rank(%ctx: !hip.context, %m: index, %n: index,
                                   %shape: memref<2xi64>) -> memref<0x4xf32> {
  %data = memref.alloc(%m, %n) : memref<?x?xf32>
  %ret = memref.reshape %data(%shape)
      : (memref<?x?xf32>, memref<2xi64>) -> memref<0x4xf32>
  return %ret : memref<0x4xf32>
}

// --- A view of an output returned in a second slot. The alloc is requested for
//     slot 0 only; slot 1 (a different shape) gets its own hip.alloc_output
//     and a copy, so the callback sees each slot's returned shape. ---
// CHECK-LABEL: func.func @view_in_second_slot
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 0 : i64} : memref<2x4xf32>
// CHECK:         %[[VIEW:.*]] = memref.collapse_shape %[[OUT0]]
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<8xf32>
// CHECK-NEXT:    memref.copy %[[VIEW]], %[[OUT1]]
// CHECK:         return %[[OUT0]], %[[OUT1]]
func.func @view_in_second_slot(%ctx: !hip.context)
    -> (memref<2x4xf32>, memref<8xf32>) {
  %a = memref.alloc() : memref<2x4xf32>
  %v = memref.collapse_shape %a [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  return %a, %v : memref<2x4xf32>, memref<8xf32>
}

// --- The view comes first: the alloc takes the lowest slot (0) and is
//     stamped for the view's shape; slot 1 is the plain buffer and is copied. ---
// CHECK-LABEL: func.func @view_in_first_slot
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}) {hipdnn.abi_groups = array<i64: 2>, hipdnn.abi_shape = array<i64: 8>, out_idx = 0 : i64} : memref<2x4xf32>
// CHECK:         %[[VIEW:.*]] = memref.collapse_shape %[[OUT0]]
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<2x4xf32>
// CHECK-NEXT:    memref.copy %[[OUT0]], %[[OUT1]]
// CHECK:         return %[[VIEW]], %[[OUT1]]
func.func @view_in_first_slot(%ctx: !hip.context)
    -> (memref<8xf32>, memref<2x4xf32>) {
  %a = memref.alloc() : memref<2x4xf32>
  %v = memref.collapse_shape %a [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  return %v, %a : memref<8xf32>, memref<2x4xf32>
}

// --- Dynamic chain of two reshapes returned alone: the callback cannot
//     describe [?,8,1] from the internal [?,1,8] buffer, so the compute buffer
//     stays internal and the returned view is copied into an output of the
//     returned shape. ---
// CHECK-LABEL: func.func @dynamic_reshape_chain
// CHECK:         %[[DATA:.*]] = memref.alloc(%{{.*}}) : memref<?x1x8xf32>
// CHECK:         %[[COL:.*]] = memref.collapse_shape %[[DATA]]
// CHECK:         %[[VIEW:.*]] = memref.expand_shape %[[COL]]
// CHECK:         %[[D0:.*]] = memref.dim %[[VIEW]], %c0
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %[[D0]]) {out_idx = 0 : i64} : memref<?x8x1xf32>
// CHECK:         memref.copy %[[VIEW]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @dynamic_reshape_chain(%ctx: !hip.context, %n: index)
    -> memref<?x8x1xf32> {
  %data = memref.alloc(%n) : memref<?x1x8xf32>
  %col = memref.collapse_shape %data [[0, 1], [2]]
       : memref<?x1x8xf32> into memref<?x8xf32>
  %view = memref.expand_shape %col [[0], [1, 2]] output_shape [%n, 8, 1]
        : memref<?x8xf32> into memref<?x8x1xf32>
  return %view : memref<?x8x1xf32>
}

// --- The same chain behind a memref.cast that erases the static extents. ---
// CHECK-LABEL: func.func @dynamic_reshape_chain_cast
// CHECK:         %[[DATA:.*]] = memref.alloc(%{{.*}}) : memref<?x1x8xf32>
// CHECK:         %[[CST:.*]] = memref.cast
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?x?x?xf32>
// CHECK:         memref.copy %[[CST]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @dynamic_reshape_chain_cast(%ctx: !hip.context, %n: index)
    -> memref<?x?x?xf32> {
  %data = memref.alloc(%n) : memref<?x1x8xf32>
  %col = memref.collapse_shape %data [[0, 1], [2]]
       : memref<?x1x8xf32> into memref<?x8xf32>
  %view = memref.expand_shape %col [[0], [1, 2]] output_shape [%n, 8, 1]
        : memref<?x8xf32> into memref<?x8x1xf32>
  %cast = memref.cast %view : memref<?x8x1xf32> to memref<?x?x?xf32>
  return %cast : memref<?x?x?xf32>
}

// --- A view with a strided type returned in a second slot: the copy target
//     has the identity layout (a layout-carrying type cannot be allocated) and
//     is cast back to the returned type. ---
// CHECK-LABEL: func.func @strided_cast_second_slot
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 0 : i64} : memref<?x8xf32>
// CHECK:         %[[VIEW:.*]] = memref.cast %[[OUT0]] : memref<?x8xf32> to memref<?x8xf32, strided<[8, 1], offset: ?>>
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<?x8xf32>
// CHECK-NEXT:    memref.copy %[[VIEW]], %[[OUT1]]
// CHECK-NEXT:    %[[RES:.*]] = memref.cast %[[OUT1]] : memref<?x8xf32> to memref<?x8xf32, strided<[8, 1], offset: ?>>
// CHECK:         return %[[OUT0]], %[[RES]]
func.func @strided_cast_second_slot(%ctx: !hip.context, %n: index)
    -> (memref<?x8xf32>, memref<?x8xf32, strided<[8, 1], offset: ?>>) {
  %a = memref.alloc(%n) : memref<?x8xf32>
  %v = memref.cast %a
     : memref<?x8xf32> to memref<?x8xf32, strided<[8, 1], offset: ?>>
  return %a, %v
       : memref<?x8xf32>, memref<?x8xf32, strided<[8, 1], offset: ?>>
}

// --- Negative: two reshapes that restore the same dynamic shape need no copy
//     and no stamp; the single zero-copy hip.alloc_output stays. ---
// CHECK-LABEL: func.func @equal_shape_reshape_chain
// CHECK-NOT:     memref.alloc
// CHECK:         hip.alloc_output(%{{.*}}) {out_idx = 0 : i64} : memref<?x4xf32>
// CHECK-NOT:     hip.alloc_output
// CHECK-NOT:     memref.copy
func.func @equal_shape_reshape_chain(%ctx: !hip.context, %n: index)
    -> memref<?x4xf32> {
  %data = memref.alloc(%n) : memref<?x4xf32>
  %col = memref.collapse_shape %data [[0, 1]] : memref<?x4xf32> into memref<?xf32>
  %view = memref.expand_shape %col [[0, 1]] output_shape [%n, 4]
        : memref<?xf32> into memref<?x4xf32>
  return %view : memref<?x4xf32>
}

// --- Two reshapes return to the same type, but with two dynamic extents the
//     type does not prove the runtime shape: here [%m, %n] comes back as
//     [%n, %m]. The returned view is copied into an output of its own shape. ---
// CHECK-LABEL: func.func @equal_type_swapped_extents
// CHECK:         %[[DATA:.*]] = memref.alloc(%{{.*}}, %{{.*}}) : memref<?x?xf32>
// CHECK:         %[[VIEW:.*]] = memref.expand_shape
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?x?xf32>
// CHECK:         memref.copy %[[VIEW]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @equal_type_swapped_extents(%ctx: !hip.context, %m: index,
                                      %n: index) -> memref<?x?xf32> {
  %a = memref.alloc(%m, %n) : memref<?x?xf32>
  %c = memref.collapse_shape %a [[0, 1]] : memref<?x?xf32> into memref<?xf32>
  %e = memref.expand_shape %c [[0, 1]] output_shape [%n, %m]
     : memref<?xf32> into memref<?x?xf32>
  return %e : memref<?x?xf32>
}

// --- The lowest slot holds a view that needs a copy, and the plain buffer is
//     returned in a higher slot: the alloc stays a memref.alloc and both slots
//     are copied (each gets its own request). ---
// CHECK-LABEL: func.func @needs_copy_view_and_buffer
// CHECK:         %[[DATA:.*]] = memref.alloc(%{{.*}}) : memref<?x1x8xf32>
// CHECK:         %[[VIEW:.*]] = memref.expand_shape
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?x8x1xf32>
// CHECK-NEXT:    memref.copy %[[VIEW]], %[[OUT0]]
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<?x1x8xf32>
// CHECK-NEXT:    memref.copy %[[DATA]], %[[OUT1]]
// CHECK:         return %[[OUT0]], %[[OUT1]]
func.func @needs_copy_view_and_buffer(%ctx: !hip.context, %n: index)
    -> (memref<?x8x1xf32>, memref<?x1x8xf32>) {
  %data = memref.alloc(%n) : memref<?x1x8xf32>
  %col = memref.collapse_shape %data [[0, 1], [2]]
       : memref<?x1x8xf32> into memref<?x8xf32>
  %view = memref.expand_shape %col [[0], [1, 2]] output_shape [%n, 8, 1]
        : memref<?x8xf32> into memref<?x8x1xf32>
  return %view, %data : memref<?x8x1xf32>, memref<?x1x8xf32>
}

// --- Three slots: the buffer keeps slot 0; each later slot is copied. ---
// CHECK-LABEL: func.func @three_slots
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 0 : i64} : memref<2x4xf32>
// CHECK:         %[[VIEW:.*]] = memref.collapse_shape %[[OUT0]]
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<8xf32>
// CHECK-NEXT:    memref.copy %[[VIEW]], %[[OUT1]]
// CHECK:         %[[OUT2:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 2 : i64} : memref<8xf32>
// CHECK-NEXT:    memref.copy %[[VIEW]], %[[OUT2]]
// CHECK:         return %[[OUT0]], %[[OUT1]], %[[OUT2]]
func.func @three_slots(%ctx: !hip.context)
    -> (memref<2x4xf32>, memref<8xf32>, memref<8xf32>) {
  %a = memref.alloc() : memref<2x4xf32>
  %v = memref.collapse_shape %a [[0, 1]] : memref<2x4xf32> into memref<8xf32>
  return %a, %v, %v : memref<2x4xf32>, memref<8xf32>, memref<8xf32>
}

// --- A single expand that splits one dynamic extent into two is allocated at
//     the external rank (no copy for slot 0); the plain buffer returned in slot
//     1 is copied. ---
// CHECK-LABEL: func.func @multi_dyn_expand_and_buffer
// CHECK:         %[[OUT0:.*]] = hip.alloc_output(%{{.*}}, %{{.*}}) {out_idx = 0 : i64} : memref<?x?x4xf32>
// CHECK:         %[[COL:.*]] = memref.collapse_shape %[[OUT0]]
// CHECK:         %[[EXP:.*]] = memref.expand_shape %[[COL]]
// CHECK:         %[[OUT1:.*]] = hip.alloc_output(%{{.*}}) {out_idx = 1 : i64} : memref<?x4xf32>
// CHECK-NEXT:    memref.copy %[[COL]], %[[OUT1]]
// CHECK:         return %[[EXP]], %[[OUT1]]
func.func @multi_dyn_expand_and_buffer(%ctx: !hip.context, %m: index)
    -> (memref<?x?x4xf32>, memref<?x4xf32>) {
  %n = arith.muli %m, %m : index
  %a = memref.alloc(%n) : memref<?x4xf32>
  %e = memref.expand_shape %a [[0, 1], [2]] output_shape [%m, %m, 4]
     : memref<?x4xf32> into memref<?x?x4xf32>
  return %e, %a : memref<?x?x4xf32>, memref<?x4xf32>
}
