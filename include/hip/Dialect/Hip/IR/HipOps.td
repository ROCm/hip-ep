//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_OPS
#define HIP_OPS

include "hip/Dialect/Hip/IR/HipDialect.td"
include "hip/Dialect/Hip/IR/HipEnums.td"
include "hip/Dialect/Hip/IR/HipDpsOpInterface.td"
include "hip/Dialect/Hip/IR/HipOpStateInterface.td"
include "hip/Dialect/Hip/IR/HipOutlinedCallOpInterface.td"
include "hip/Dialect/Hip/IR/HipElementMoveInterface.td"
include "hip/Dialect/Hip/IR/HipTypes.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

class Hip_Op<string mnemonic, list<Trait> traits = []> :
    Op<Hip_Dialect, mnemonic, traits>;

// Base class for all HIP destination-passing-style (DPS) compute ops.
//
// Provides:
//   - MemoryEffectsOpInterface
//   - DestinationStyleOpInterface (`getDpsInitsMutable` is op-defined)
//   - HipDpsOpInterface (carries the shared default `reifyResultShapes`)
//   - ReifyRankedShapedTypeOpInterface (decl; body auto-emitted below)
//   - Variadic<AnyRankedTensor>:$result_tensors (empty in memref mode)
//
// Select shape behavior with the named families below.
// Shared families generate forwarding methods. Operations with other rules
// implement reification in HipReifyResultShapesImpl.cpp.
class Hip_DpsOp<string mnemonic, list<Trait> traits = []> :
    Hip_Op<mnemonic, !listconcat([
        DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
        DeclareOpInterfaceMethods<DestinationStyleOpInterface,
                                  ["getDpsInitsMutable"]>,
        HipDpsOpInterface,
        DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
                                  ["reifyResultShapes"]>
      ],
      traits)> {
  let results = (outs Variadic<AnyRankedTensor>:$result_tensors);
}

// Infer the single tensor result type from the destination type.
// Memref operations have no SSA results.
class Hip_DpsOp_WithInfer<string mnemonic,
                          string outsAccessor = "Output",
                          list<Trait> traits = []> :
    Hip_DpsOp<mnemonic, !listconcat([
        DeclareOpInterfaceMethods<InferTypeOpInterface,
                                  ["inferReturnTypes"]>
      ], traits)> {
  code inferClassDefinition = !strconcat([{
      ::llvm::LogicalResult $cppClass::inferReturnTypes(
          ::mlir::MLIRContext *,
          ::std::optional<::mlir::Location>,
          ::mlir::ValueRange operands,
          ::mlir::DictionaryAttr attrs,
          ::mlir::PropertyRef props,
          ::mlir::RegionRange regions,
          ::llvm::SmallVectorImpl<::mlir::Type> &results) {
        $cppClass::Adaptor adaptor(operands, attrs, props, regions);
        ::mlir::Value outs = adaptor.get}], outsAccessor, [{();
        if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(
                outs.getType()))
          results.push_back(t);
        return ::mlir::success();
      }
    }]);
  let extraClassDefinition = inferClassDefinition;
}

// Query destination shapes through the shared HipDpsOpInterface implementation.
class Hip_DpsOp_AutoReify<string mnemonic, list<Trait> traits = []> :
    Hip_DpsOp<mnemonic, traits> {
  code reifyClassDefinition = [{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::llvm::cast<::mlir::hip::HipDpsOp>(getOperation())
          .reifyResultShapes(b, reified);
    }
  }];
  let extraClassDefinition = reifyClassDefinition;
}

// Generate both type inference and destination-shape reification.
class Hip_DpsOp_AutoReifyInfer<string mnemonic,
                               string outsAccessor = "Output",
                               list<Trait> traits = []> :
    Hip_DpsOp_WithInfer<mnemonic, outsAccessor, traits> {
  code reifyClassDefinition = [{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::llvm::cast<::mlir::hip::HipDpsOp>(getOperation())
          .reifyResultShapes(b, reified);
    }
  }];
  let extraClassDefinition = reifyClassDefinition # inferClassDefinition;
}

// A K-quant product whose values may also be written in Q8_1: the result
// types are the output's and, when there is one, the quantized output's.
class Hip_DpsOp_AutoReifyInferQ8Out<string mnemonic,
                                    list<Trait> traits = []> :
    Hip_DpsOp<mnemonic, !listconcat([
        DeclareOpInterfaceMethods<InferTypeOpInterface, ["inferReturnTypes"]>
      ], traits)> {
  let extraClassDefinition = [{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::llvm::cast<::mlir::hip::HipDpsOp>(getOperation())
          .reifyResultShapes(b, reified);
    }
    ::llvm::LogicalResult $cppClass::inferReturnTypes(
        ::mlir::MLIRContext *, ::std::optional<::mlir::Location>,
        ::mlir::ValueRange operands, ::mlir::DictionaryAttr attrs,
        ::mlir::PropertyRef props, ::mlir::RegionRange regions,
        ::llvm::SmallVectorImpl<::mlir::Type> &results) {
      $cppClass::Adaptor adaptor(operands, attrs, props, regions);
      for (::mlir::Value outs :
           {adaptor.getOutput(), adaptor.getQuantizedOutput()})
        if (outs)
          if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(
                  outs.getType()))
            results.push_back(t);
      return ::mlir::success();
    }
  }];
}

// Quantized I/O of a float kernel.
//
// An op that lists these attributes can take the place of a
// `hip.dequantize_linear -> op -> hip.quantize_linear` chain (per-tensor
// parameters, one 8- or 16-bit storage type on both ends). When they are
// present the op's data input and output hold quantized codes; its kernel
// dequantizes each element it reads and quantizes each element it writes, in
// registers, and computes in float as before:
//
//   x   = (code_in - qdq_input_zp) * qdq_input_scale
//   y   = op(x)
//   out = saturate(round(y / qdq_output_scale) + qdq_output_zp)
//
// which is the arithmetic of the two ops it replaces, so the codes are the
// same. All four attributes are present or none is; without them the op is
// the float op. `hip-fusion-transform` creates the quantized form
// (fusion_pattern/QdqKernelIo.pdll); `mlir::hip::getQdqIo` reads it and
// `verifyQdqIo` checks it (HipQdqIo.h).
//
// Usage: `let arguments = !con((ins ...), Hip_QdqIoAttrs);`. The generated
// builders then take the four attributes; an op that is built from values
// alone also declares a builder for the float form.
defvar Hip_QdqIoAttrs = (ins
  OptionalAttr<F32Attr>:$qdq_input_scale,
  OptionalAttr<I64Attr>:$qdq_input_zp,
  OptionalAttr<F32Attr>:$qdq_output_scale,
  OptionalAttr<I64Attr>:$qdq_output_zp
);

// A second quantized data input of an op with Hip_QdqIoAttrs (the skip of a
// residual layer norm): it is dequantized like the first, with a scale and a
// zero point of its own, and has the same storage type. Present exactly when
// the four attributes are.
defvar Hip_QdqSecondInputAttrs = (ins
  OptionalAttr<F32Attr>:$qdq_input2_scale,
  OptionalAttr<I64Attr>:$qdq_input2_zp
);

// Parameterized sub-base for ONNX-style reduction ops (reduce_sum,
// reduce_max, reduce_prod). Auto-emits a `reifyResultShapes` body
// that calls `mlir::hip::reifyReductionShape` — which tries
// `reifyReductionWithKeepdims` first to recover per-input-dim
// mappings from a constant `axes` operand and falls back to the
// shared `HipDpsOp` outs-lift default when `axes` is not a
// recognised constant. Each leaf op contributes only its TableGen
// declaration; no per-op `.cpp` thunk is needed.
//
// Contract on the leaf op: must declare operands `$data` (input
// tensor), `$axes` (rank-1 i64 tensor), `$output` (DPS init),
// integer attributes `$keepdims` and `$noop_with_empty_axes`.
class Hip_DpsOp_Reduction<string mnemonic, list<Trait> traits = []> :
    Hip_DpsOp_WithInfer<mnemonic, /*outsAccessor=*/"Output", traits> {
  code reifyClassDefinition = [{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::mlir::hip::reifyReductionShape(
          b, getLoc(), getData(), getAxes(),
          getKeepdims(), getNoopWithEmptyAxes(),
          getOperation(), reified);
    }
  }];
  let extraClassDefinition = reifyClassDefinition # inferClassDefinition;
}

// Parameterized sub-base for elementwise NumPy-broadcast ops (add,
// mul, sub, div, min, mod, equal, less, and, where, miopen.add).
// Auto-emits a `reifyResultShapes` body that calls
// `mlir::hip::reifyBroadcastShapeFor` with the broadcast input
// operands — output element type is independent of this reify path
// and is taken from the `outs` operand by the converter.
//
// `operandGetters` is the list of ODS-generated accessor stems for
// the broadcast inputs, in right-alignment order. The auto-emitted
// body builds a `{getXX(), getYY(), ...}` initialiser list from
// these names. Most ops pass `["Lhs", "Rhs"]`; ops with non-default
// operand naming pass that naming (`["A", "B"]` for `miopen.add`,
// `["Condition", "X", "Y"]` for `where`).
//
// `outsAccessor` defaults to `"Output"`; pass the leaf op's actual
// outs accessor stem (e.g. `"C"` for `miopen.add`) so the inherited
// auto-emitted `inferReturnTypes` reads the correct outs type.
class Hip_DpsOp_Broadcast<string mnemonic, list<string> operandGetters,
                          string outsAccessor = "Output",
                          list<Trait> traits = []> :
    Hip_DpsOp_WithInfer<mnemonic, outsAccessor, traits> {
  code reifyClassDefinition = !strconcat([{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::mlir::hip::reifyBroadcastShapeFor(
          b, getLoc(), {
  }],
  !interleave(!foreach(g, operandGetters, "get" # g # "()"), ", "),
  [{}, getOperation(), reified);
    }
  }]);
  let extraClassDefinition = reifyClassDefinition # inferClassDefinition;
}

// Accepts both ranked tensor (pre-bufferization) and memref (post-bufferization).
def Hip_TensorOrMemRef : AnyTypeOf<[AnyRankedTensor, AnyMemRef],
                                    "ranked tensor or memref">;

def Hip_AllocOp : Hip_Op<"alloc",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Allocate device memory";
  let description = [{
    Allocates device memory using HIP and returns a memref.

    Example:
    ```mlir
    %x = hip.alloc(%ctx, %N) : memref<?x128xf32, 1>
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Variadic<Index>:$dynamicSizes
  );
  let results = (outs AnyMemRef:$memref);

  let assemblyFormat = [{
    `(` $ctx (`,` $dynamicSizes^ )? `)` attr-dict `:` type($memref)
  }];
}

def Hip_GetPoolOp : Hip_Op<"get_pool",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Get a runtime-owned GPU memory pool (grow-on-demand)";
  let description = [{
    Returns a reference to one of the runtime-managed GPU memory pools.  The
    runtime guarantees that the returned buffer is at least %pool_size bytes.
    If the current pool is smaller, the runtime grows it (realloc)
    transparently.

    The optional `domain_id` attribute selects which pool to access (default
    0).  hip-pool-allocs partitions a function's pooled allocs into
    independent dominance domains and emits one hip.get_pool per domain;
    domains are independent so growing one does not affect any other.  Old
    single-pool textual MLIR (without the attribute) parses as
    `domain_id = 0`, and the printer omits the attribute when it equals the
    default — single-domain output is bit-identical to pre-multi-domain IR.

    Example:
    ```mlir
    %pool0 = hip.get_pool(%ctx, %size_a) : memref<?xi8>
    %pool1 = hip.get_pool(%ctx, %size_b) {domain_id = 1 : i64} : memref<?xi8>
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Index:$pool_size,
                       DefaultValuedAttr<I64Attr, "0">:$domain_id);
  let results = (outs AnyMemRef:$pool);
  let assemblyFormat = "`(` $ctx `,` $pool_size `)` attr-dict `:` type($pool)";
}

def Hip_DeclarePoolOp : Hip_Op<"declare_pool", [MemoryEffects<[MemWrite]>]> {
  let summary = "Declare an upper bound on a memory pool's size";
  let description = [{
    Tells the runtime that this function's `hip.get_pool` with the same
    `domain_id` asks for at most `bound` bytes during the current invocation. An
    outlined body that reuses the domain is not covered. The runtime
    records the bound and allocates nothing, so consumers that size themselves
    from free device memory can leave room for a pool that is acquired later.
    A pool without a declaration has no known bound.

    Example:
    ```mlir
    hip.declare_pool(%ctx, %bound) {domain_id = 1 : i64}
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Index:$bound,
                       DefaultValuedAttr<I64Attr, "0">:$domain_id);
  let assemblyFormat = "`(` $ctx `,` $bound `)` attr-dict";
}

def Hip_GetHostScratchOp : Hip_Op<"get_host_scratch",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Get the runtime-owned host-mapped scratch buffer (grow-on-demand)";
  let description = [{
    Returns a reference to the runtime-managed host-mapped scratch buffer.
    Memory is hipHostMalloc(hipHostMallocMapped) — host-writable AND
    GPU-readable. Used by hip-materialize-host-scalars to redirect tiny
    host-fed memref.alloc ops away from the GPU pool (which on some targets
    is real device memory and SEGVs on host stores). Grow-on-demand semantics
    mirror hip.get_pool.

    Example:
    ```mlir
    %scratch = hip.get_host_scratch(%ctx, %size) : memref<?xi8>
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Index:$scratch_size);
  let results = (outs AnyMemRef:$scratch);
  let assemblyFormat = "`(` $ctx `,` $scratch_size `)` attr-dict `:` type($scratch)";
}

// An identity memref covering a contiguous run of elements of another memref.
// memref.view can only do this from a flat i8 buffer, and memref.reinterpret_cast
// cannot change the element type, so the packed concat-slot rewrite needs its
// own op. The lowering shifts the aligned pointer and stores a zero descriptor
// offset, which is the pointer every HIP lowering already loads.
def Hip_PackedViewOp : Hip_Op<"packed_view", [
    Pure,
    DeclareOpInterfaceMethods<ViewLikeOpInterface, ["getViewSource"]>
  ]> {
  let summary = "Identity memref for a contiguous span of another memref";
  let description = [{
    Names `result`, an identity-layout memref, as the contiguous elements of
    `source` beginning at `element_offset` (counted in elements). `source`
    must be identity layout, and both memrefs share an element type and a
    memory space. The result's aligned pointer is the first element of the
    span, so a lowering that loads only that pointer addresses the span.

    Example:
    ```mlir
    %slot = hip.packed_view %cat[%c16]
        : memref<1x8x2x2xf32> to memref<1x4x2x2xf32>
    ```
  }];
  let arguments = (ins AnyMemRef:$source, Index:$element_offset);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = [{
    $source `[` $element_offset `]` attr-dict
    `:` type($source) `to` type($result)
  }];
  let hasVerifier = 1;
}

def Hip_IsContiguousOp : Hip_Op<"is_contiguous", [Pure]> {
  let summary = "Whether a memref is packed row-major at runtime";
  let description = [{
    Returns true when the runtime descriptor of `source` addresses a dense
    row-major block: every dimension whose extent is not 1 has the stride
    implied by the inner extents, and the first element is aligned to
    `alignment` bytes. A dimension of extent 1 constrains nothing, so a slice
    that is strided in general can be contiguous for particular extents.

    Example:
    ```mlir
    %dense = hip.is_contiguous %slice {alignment = 16 : i64}
        : memref<?x?x2048xf16, strided<[?, 6144, 1], offset: 2048>>
    ```
  }];
  let arguments = (ins AnyMemRef:$source, I64Attr:$alignment);
  let results = (outs I1:$result);
  let assemblyFormat = "$source attr-dict `:` type($source)";
  let hasVerifier = 1;
}

def Hip_ContiguousAliasOp : Hip_Op<"contiguous_alias", [
    Pure,
    DeclareOpInterfaceMethods<ViewLikeOpInterface, ["getViewSource"]>
  ]> {
  let summary = "Identity-layout alias of a memref that is dense at runtime";
  let description = [{
    Names `source`'s elements through an identity-layout memref of the same
    shape whose aligned pointer is `source`'s first element. The alias only
    addresses the same elements when `hip.is_contiguous` holds for `source`;
    otherwise it must not be read.

    Example:
    ```mlir
    %alias = hip.contiguous_alias %slice
        : memref<?x2048xf16, strided<[6144, 1], offset: ?>>
          to memref<?x2048xf16>
    ```
  }];
  let arguments = (ins AnyMemRef:$source);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = [{
    $source attr-dict `:` type($source) `to` type($result)
  }];
  let hasVerifier = 1;
}

def Hip_AllocOutputOp : Hip_Op<"alloc_output",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Obtain a graph-output buffer from the EP output allocator";
  let description = [{
    Allocates the buffer for graph output `out_idx` via the EP-supplied output
    allocator, at the point in the graph where the output shape is known.
    Operands: runtime context + one Index per dynamic dim of the result memref
    (same operand convention as hip.alloc). The `out_idx` attribute identifies
    which graph output this buffer is.

    Unlike hip.alloc / hip.get_pool / hip.get_host_scratch, this op intentionally
    does NOT carry an Allocate memory effect: the buffer is EP/runtime-owned (it
    is a graph output), so hip-pool-allocs must not pool it. A custom pipeline
    that enables ownership-based buffer deallocation must not free it either.
    It DOES carry a Write effect so later DCE/CSE cannot drop or merge it -- see
    AllocOutputOp::getEffects in HipDialect.cpp for the rationale.

    Example:
    ```mlir
    %out = hip.alloc_output(%ctx, %M, %N) {out_idx = 0 : i64} : memref<?x?xf16>
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Variadic<Index>:$dynamicSizes,
                       I64Attr:$out_idx);
  let results = (outs AnyMemRef:$memref);
  let assemblyFormat = [{
    `(` $ctx (`,` $dynamicSizes^ )? `)` attr-dict `:` type($memref)
  }];
  let hasVerifier = 1;
}

// ===== Control flow ==========================================================

def Hip_LoopOp : Hip_Op<"loop",
    [AttrSizedOperandSegments,
     DeclareOpInterfaceMethods<HipOutlinedCallOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<DestinationStyleOpInterface,
                               ["getDpsInitsMutable"]>,
     DeclareOpInterfaceMethods<InferTypeOpInterface,
                               ["inferReturnTypes"]>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Outlined-body counted/conditional loop";
  let description = [{
    Runtime-driven loop with an outlined body function. Each iteration
    invokes `$body_func` with the iteration index, the current condition,
    the loop-carried values, and the captured outer-graph values. The
    body updates the loop-carried values and returns a new condition.

    Operand layout:
      - `$ctx`: `!hip.context` (always first).
      - `$max_trip_count`: `index` — the trip count `M` (ONNX Loop input 0).
      - `$cond_init`: optional `i1` — initial condition (ONNX Loop input 1).
      - `$v_init`: variadic, length must equal `$num_loop_carried` — initial
        values for loop-carried tensors/memrefs; types must match the op's
        result types.
      - `$captures`: variadic — outer-graph values used inside the body
        that are not loop-carried (e.g. constant tensors A, B).

    Result types match `$v_init` types and correspond to the loop-carried
    values after the final iteration.

    If `$cond_is_passthrough` is set, the outlining pass has verified that
    the body's yielded `cond_out` is SSA-equal to its `cond_in` block
    argument. The LLVM lowering then picks the fast-path runtime function
    `hipdnn_ep_run_counted_loop` (no per-iter device->host cond sync).
    Otherwise the slow-path `hipdnn_ep_run_loop` is used (matches ORT CUDA
    EP / MIGraphX behavior).

    Example:
    ```mlir
    %v_final = hip.loop(%ctx, %M, %cond_init)
                   iter_args(%acc_init : tensor<16x16xf32>)
                   captures(%A, %B : tensor<?x16x16xf32>,
                                     tensor<16x16xf32>)
                   -> (tensor<16x16xf32>)
                   body @loop_body_n0
                   {num_loop_carried = 1 : i32, cond_is_passthrough}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Index:$max_trip_count,
    Optional<I1>:$cond_init,
    Variadic<Hip_TensorOrMemRef>:$v_init,
    Variadic<AnyType>:$captures,
    FlatSymbolRefAttr:$body_func,
    I32Attr:$num_loop_carried,
    UnitAttr:$cond_is_passthrough
  );

  // v_final is non-empty only at the tensor level (DPS convention).
  // After bufferization + loop-body out-param promotion, the results are
  // eliminated and v_init carries the writes via its memref descriptors.
  let results = (outs Variadic<AnyRankedTensor>:$v_final);

  let assemblyFormat = [{
    `(` $ctx `,` $max_trip_count (`,` $cond_init^)? `)`
    ( `iter_args` `(` $v_init^ `:` type($v_init) `)` )?
    ( `captures` `(` $captures^ `:` type($captures) `)` )?
    ( `->` `(` type($v_final)^ `)` )?
    `body` $body_func
    attr-dict
  }];

  let hasVerifier = 1;
}

def Hip_ScanOp : Hip_Op<"scan",
    [AttrSizedOperandSegments,
     DeclareOpInterfaceMethods<HipOutlinedCallOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<DestinationStyleOpInterface,
                               ["getDpsInitsMutable"]>,
     DeclareOpInterfaceMethods<InferTypeOpInterface,
                               ["inferReturnTypes"]>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Outlined-body ONNX Scan";
  let description = [{
    Executes an outlined Scan body once for every slice of the scan inputs.
    The first `$num_state_variables` init operands are loop-carried state
    buffers; the remaining inits are the stacked scan-output buffers.
    After bufferization, `$state_scratch` contains one caller-owned temporary
    per state variable. These temporaries keep delayed state writeback from
    aliasing either the state inputs or the caller's other pooled buffers.

    This initial implementation accepts forward scans on axis zero. The
    outlining pass validates the ONNX axis/direction attributes before
    creating this op.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Variadic<Hip_TensorOrMemRef>:$scan_inputs,
    Variadic<AnyType>:$captures,
    Variadic<Hip_TensorOrMemRef>:$state_scratch,
    Variadic<Hip_TensorOrMemRef>:$inits,
    FlatSymbolRefAttr:$body_func,
    I32Attr:$num_state_variables,
    I32Attr:$num_scan_inputs,
    I32Attr:$num_scan_outputs
  );

  let results = (outs Variadic<AnyRankedTensor>:$outputs);

  let assemblyFormat = [{
    `(` $ctx `)`
    `scan_inputs` `(` $scan_inputs `:` type($scan_inputs) `)`
    ( `captures` `(` $captures^ `:` type($captures) `)` )?
    ( `state_scratch` `(` $state_scratch^ `:` type($state_scratch) `)` )?
    `outs` `(` $inits `:` type($inits) `)`
    ( `->` `(` type($outputs)^ `)` )?
    `body` $body_func
    attr-dict
  }];

  let hasVerifier = 1;
}

def Hip_IfOp : Hip_Op<"if",
    [AttrSizedOperandSegments,
     DeclareOpInterfaceMethods<HipOutlinedCallOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<DestinationStyleOpInterface,
                               ["getDpsInitsMutable"]>,
     DeclareOpInterfaceMethods<InferTypeOpInterface,
                               ["inferReturnTypes"]>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Outlined then/else conditional";
  let description = [{
    Runtime-driven conditional with outlined then/else body functions.
    Exactly one branch executes per invocation; its outputs are written
    into the DPS `o_init` buffers (tensor mode) or returned via out-params
    (memref mode post-bufferization).

    Operand layout:
      - `$ctx`: `!hip.context` (always first).
      - `$cond`: `i1` — branch selector (true -> then, false -> else).
      - `$o_init`: variadic, length must equal `$num_outputs` — destination
        buffers for branch outputs; types must match the op's result types.
      - `$captures`: variadic — outer-graph values used inside either
        branch that are not subgraph block arguments.

    Result types match `$o_init` types in tensor mode.

    Example:
    ```mlir
    %out = hip.if(%ctx, %cond)
               outs(%out_init : tensor<5xf32>)
               then @main_if_then_n0 else @main_if_else_n0
               {num_outputs = 1 : i32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    I1:$cond,
    Variadic<Hip_TensorOrMemRef>:$o_init,
    Variadic<AnyType>:$captures,
    FlatSymbolRefAttr:$then_func,
    FlatSymbolRefAttr:$else_func,
    I32Attr:$num_outputs
  );

  let results = (outs Variadic<AnyRankedTensor>:$outputs);

  let assemblyFormat = [{
    `(` $ctx `,` $cond `)`
    ( `outs` `(` $o_init^ `:` type($o_init) `)` )?
    ( `captures` `(` $captures^ `:` type($captures) `)` )?
    ( `->` `(` type($outputs)^ `)` )?
    `then` $then_func `else` $else_func
    attr-dict
  }];

  let hasVerifier = 1;
}

def Hip_IfResultDimOp : Hip_Op<"if_result_dim",
    [Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Run-time size of one dynamic dimension of a hip.if output";
  let description = [{
    Size of dimension `$dim` of output `$result_index` of the hip.if whose
    branches are `$then_func` / `$else_func`, for the branch `$cond` selects.
    `$captures` are that hip.if's captures, in the same order.

    `onnx-if-outline` emits this op to size the `tensor.empty` o_init of an
    output whose type has a `?` dimension. The branch bodies are still ONNX
    there, so the size is not yet known. `hip-resolve-if-result-dims` replaces
    the op after conversion: it rebuilds each branch's size from its captures
    on the host and selects between them on `$cond`. The op must not survive
    to bufferization; the pipeline checks that before bufferizing.

    `$then_func` and `$else_func` must name func.func ops, each with more
    than `$result_index` results, and `$dim` must be a dimension of that
    result when it is a ranked tensor.

    Example:
    ```mlir
    %d1 = hip.if_result_dim(%cond) captures(%ids : tensor<?x?xi64>)
              then @main_graph_if_then_n0 else @main_graph_if_else_n1
              {result_index = 0 : i32, dim = 1 : i64}
    %init = tensor.empty(%d1) : tensor<1x?xf32>
    ```
  }];

  let arguments = (ins
    I1:$cond,
    Variadic<AnyType>:$captures,
    FlatSymbolRefAttr:$then_func,
    FlatSymbolRefAttr:$else_func,
    I32Attr:$result_index,
    I64Attr:$dim
  );

  let results = (outs Index:$size);

  let assemblyFormat = [{
    `(` $cond `)`
    ( `captures` `(` $captures^ `:` type($captures) `)` )?
    `then` $then_func `else` $else_func
    attr-dict
  }];
  let hasVerifier = 1;
}

def Hip_FreeOp : Hip_Op<"free",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Free device memory";
  let description = [{
    Frees device memory allocated with hip.alloc.

    Example:
    ```mlir
    hip.free(%ctx, %x) : memref<?x128xf32, 1>
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    AnyMemRef:$memref
  );

  let assemblyFormat = [{
    `(` $ctx `,` $memref `)` attr-dict `:` type($memref)
  }];
}

// ===== Constant Management ===================================================

def Hip_ConstantOp : Hip_Op<"constant", [Pure]> {
  let summary = "Policy-neutral constant tensor carrier";
  let description = [{
    Carries a statically-shaped tensor constant from a producer to
    `hip-externalize-constants`. The carrier has exactly one source:

      * `value`: an inline `DenseElementsAttr`; or
      * `location`, `offset`, and `size`: a file-backed byte range; or
      * `memory_address` and `size`: a process-local host-memory byte range.

    Producers that need a stable artifact order set `serialization_order`.
    Unordered carriers follow ordered carriers in stable module walk order.
    `symbol_name_hint` contributes only to the generated private symbol name;
    `source_name` is copied into the human-readable artifact manifest.

    Memory-address sources are process-local and non-serializable. They are
    accepted only when the production externalizer is given a FileSystem while
    the producer-owned storage is live. Textual pass invocation rejects them
    before any address is dereferenced.

    This op deliberately has no fold method. Generic canonicalization may
    reason about its purity, but only `hip-externalize-constants` may choose
    between inline and external storage.
  }];

  let arguments = (ins
    OptionalAttr<ElementsAttr>:$value,
    OptionalAttr<StrAttr>:$location,
    OptionalAttr<I64Attr>:$offset,
    OptionalAttr<I64Attr>:$memory_address,
    OptionalAttr<I64Attr>:$size,
    OptionalAttr<StrAttr>:$symbol_name_hint,
    OptionalAttr<StrAttr>:$source_name,
    OptionalAttr<I64Attr>:$serialization_order
  );
  let results = (outs AnyRankedTensor:$result);

  let extraClassDeclaration = [{
    enum class SourceKind { Inline, Memory, File };

    /// Classify the source of a verified carrier.
    SourceKind getSourceKind();
  }];

  let assemblyFormat = [{
    attr-dict `:` type($result)
  }];

  let builders = [
    OpBuilder<(ins "::mlir::RankedTensorType":$result,
                   "::mlir::DenseElementsAttr":$value), [{
      build($_builder, $_state, result, value, /*location=*/nullptr,
            /*offset=*/nullptr, /*memory_address=*/nullptr, /*size=*/nullptr,
            /*symbol_name_hint=*/nullptr, /*source_name=*/nullptr,
            /*serialization_order=*/nullptr);
    }]>,
    OpBuilder<(ins "::mlir::RankedTensorType":$result,
                   "::mlir::StringAttr":$location,
                   "::mlir::IntegerAttr":$offset,
                   "::mlir::IntegerAttr":$size), [{
      build($_builder, $_state, result, /*value=*/nullptr, location, offset,
            /*memory_address=*/nullptr, size, /*symbol_name_hint=*/nullptr,
            /*source_name=*/nullptr, /*serialization_order=*/nullptr);
    }]>,
    OpBuilder<(ins "::mlir::RankedTensorType":$result,
                   "::mlir::IntegerAttr":$memory_address,
                   "::mlir::IntegerAttr":$size), [{
      build($_builder, $_state, result, /*value=*/nullptr,
            /*location=*/nullptr, /*offset=*/nullptr, memory_address, size,
            /*symbol_name_hint=*/nullptr, /*source_name=*/nullptr,
            /*serialization_order=*/nullptr);
    }]>
  ];

  let hasVerifier = 1;
}

def Hip_GetConstantOp : Hip_Op<"get_constant", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Retrieve constant from GPU memory";
  let description = [{
    Retrieves a pre-uploaded constant from state->gpu_constants[index].

    Arguments:
    - ctx: HIP execution context (contains gpu_constants array)
    - index: Index in gpu_constants array (0, 1, 2, ...)

    Returns:
    - memref: GPU memory reference to the constant

    Example:
    ```mlir
    %weight = hip.get_constant(%ctx, %index_0) : memref<64x3x3x3xf32, 1>
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    I64:$index
  );
  let results = (outs AnyMemRef:$result);

  let assemblyFormat = [{
    `(` $ctx `,` $index `)` attr-dict `:` type($result)
  }];
}

// ===== Region ops (structural grouping, no runtime) =========================

def Hip_MiopenGraphOp : Hip_Op<"miopen.graph", [SingleBlock, NoTerminator]> {
  let summary = "MIOpen backend dispatch region";
  let description = [{
    Groups operations that should be dispatched to the MIOpen library.
    Purely structural -- inlined and erased during lowering.
  }];
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$body attr-dict";
}

def Hip_HipblasltGraphOp : Hip_Op<"hipblaslt.graph", [SingleBlock, NoTerminator]> {
  let summary = "hipBLASLt backend dispatch region";
  let description = [{
    Groups operations that should be dispatched to the hipBLASLt library.
    Purely structural -- inlined and erased during lowering.
  }];
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$body attr-dict";
}

def Hip_RocMlirOp : Hip_DpsOp_AutoReify<"rocmlir", [AttrSizedOperandSegments]> {
  let summary = "RocMlir backend dispatch";
  let description = [{
    Launches one outlined rocMLIR kernel. The kernel returns one tensor per
    `outs` operand, in order; a kernel with more than one result also writes
    values that are read outside it, such as the anchor that feeds both its
    epilogue and a residual. The compiled kernel takes the data pointers of
    `ins` and then of `outs`, in operand order.

    `prefill` lists the kernel arguments to fill before every launch, as
    (argument index, bytes per element, element bit pattern) triples. The
    bytes per element must equal the width of the argument's element type. A
    split-K kernel adds its partial sums into its output with atomics, so
    rocMLIR asks for that output to start at 0.
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$kernel,
    Hip_ContextType:$ctx,
    Variadic<Hip_TensorOrMemRef>:$inputs,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    DefaultValuedAttr<StrAttr, "\"\"">:$kernel_binary,
    DefaultValuedAttr<I64Attr, "0">:$grid_size,
    DefaultValuedAttr<I64Attr, "0">:$block_size,
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$prefill
  );

  let assemblyFormat = [{
    `(` $ctx `)` $kernel `ins` `(` $inputs `:`
    type($inputs) `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^ )?
  }];
  let hasVerifier = 1;
}

// ===== MIOpen DNN Operations =================================================

def Hip_ConvOp : Hip_DpsOp_AutoReifyInfer<
    "conv", /*outsAccessor=*/"Output", /*traits=*/[OpStateOpInterface]> {
  let summary = "Forward convolution, 1D / 2D / 3D (in-place)";
  let description = [{
    Performs forward convolution on the in-tree `hip_conv` kernel. Operand
    rank may be 3, 4 or 5 (spatial rank 1, 2 or 3); the runtime carries three
    per-axis slots and rejects anything wider.

    Uses destination-passing style: output buffer is provided as argument,
    operation writes result in-place.

    Every per-axis attribute below has one entry per spatial axis (`pads` has
    two, begin then end), so a 2D conv spells them as shown and a 3D conv adds
    a third axis.

    Attributes:
    - kernel_shape: Array of kernel dimensions [H, W]
    - strides: Array of stride values [H, W]
    - pads: Array of padding values [top, left, bottom, right]
    - dilations: Array of dilation values [H, W]
    - group: Number of groups for grouped convolution

    Example:
    ```mlir
    hip.conv(%ctx) ins(%input, %weights, %bias :
                       memref<1x3x224x224xf32, 1>,
                       memref<64x3x3x3xf32, 1>,
                       memref<64xf32, 1>)
                   outs(%output : memref<1x64x112x112xf32, 1>)
                   {kernel_shape = [3, 3], strides = [1, 1],
                    pads = [1, 1, 1, 1], dilations = [1, 1], group = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$weights,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$group
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $weights (`,` $bias^)? `:`
    type($input) `,` type($weights) (`,` type($bias)^)? `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^ )?
  }];

  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_conv",
          {});
    }
  }];
}

def Hip_ConvTransposeOp : Hip_DpsOp_AutoReify<
    "conv_transpose", /*traits=*/[OpStateOpInterface]> {
  let summary = "2D transposed convolution / deconvolution using MIOpen "
                "(in-place)";
  let description = [{
    Performs 2D transposed convolution (a.k.a. deconvolution) using MIOpen's
    `miopenTranspose` convolution mode (`miopenConvolutionForward` with a
    transpose-mode descriptor).

    Uses destination-passing style: output buffer is provided as argument,
    operation writes result in-place.

    Tensor layouts (NCHW), matching ONNX ConvTranspose:
    - input:  [N, C, H, W]            (C = input channels)
    - weights:[C, M/group, kH, kW]    (note: input channels come first, unlike
                                       the forward Conv weight layout [M, C, ...])
    - bias:   [M]                     (optional)
    - output: [N, M, H', W']          (M = weights.dim(1) * group)

    Attributes:
    - kernel_shape:    Array of kernel dimensions [kH, kW]
    - strides:         Array of stride values [sH, sW]
    - pads:            Array of padding values [top, left, bottom, right]
    - dilations:       Array of dilation values [dH, dW]
    - output_padding:  Array of extra output padding [oH, oW] (ONNX "adjs")
    - group:           Number of groups for grouped transposed convolution

    Example:
    ```mlir
    hip.conv_transpose(%ctx) ins(%input, %weights, %bias :
                       memref<1x1x3x3xf32, 1>,
                       memref<1x2x3x3xf32, 1>,
                       memref<2xf32, 1>)
                   outs(%output : memref<1x2x5x5xf32, 1>)
                   {kernel_shape = [3, 3], strides = [1, 1],
                    pads = [0, 0, 0, 0], dilations = [1, 1],
                    output_padding = [0, 0], group = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$weights,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64ArrayAttr:$output_padding,
    I64Attr:$group
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $weights (`,` $bias^)? `:`
    type($input) `,` type($weights) (`,` type($bias)^)? `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^ )?
  }];

  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_conv",
          {});
    }
  }];
}

def Hip_WinogradConvOp : Hip_DpsOp_AutoReify<
    "winograd_conv", /*traits=*/[OpStateOpInterface,
                                  AttrSizedOperandSegments]> {
  let summary = "3x3 conv as one fused Winograd F(2x2, 3x3) kernel";
  let description = [{
    A 2D fp16 or fp32 convolution with a 3x3 filter, stride 1, dilation 1, padding 1
    on every side and group 1, NCHW, computed by one fused Winograd F(2x2,
    3x3) kernel (input transform, products, output transform). The
    optional per-channel bias and the activation run inside the kernel, after
    the conv.

    `hip-winograd-conv` creates the op from a `hip.conv` and the activation
    that follows it. The kernels are compiled ahead of time with the shape as
    arguments (custom_kernels_<arch>); the compiler picks the configuration
    and records it in `waves`, `fold_at_end` and `full_transform` (the
    kernels have one output block and no channel split). `waves` 0 means not
    assigned yet. `full_transform` also says which filter store the kernel
    reads; the runtime builds that store from `weights` once per op state.

    `shape_class` allows the instance built for the shape class (bias, even H
    and W, K a multiple of 8; any C, with a faster variant for C a multiple of
    16), which the runtime takes when the shape is in that class.

    `input_guard_bytes` is the number of bytes before and after `input` that
    the kernel may read (its buffer descriptor is widened by that much so the
    edge tiles' vector loads stay in range). When it is non-zero the input
    must live in a runtime memory pool, which has slack at both ends:
    `hip-winograd-guard-inputs` copies any other input into a pooled buffer,
    and the lowering rejects an input that is not a view of `hip.get_pool`.

    `residual` (optional, with a bias and a shape in the class,
    `isResidualClass`) adds a tensor of the output's type after the activation:
    `y = post_act(act(conv + bias) * post_scale + residual)`, in fp32 on the
    accumulator and rounded to half once. It is read only; the output never
    shares its buffer.

    `output_nhwc` (with a bias and K % 8 == 0, `isLayoutClass`) stores the
    result channels-last, [N, H, W, K], with one vector store per output
    pixel; the values are those of the channels-first store. The input stays
    [N, C, H, W]. With a `residual` the residual is stored [N, H, W, K] too
    (it always has the output's type and layout). An odd H or W runs the
    odd-class instances (no residual, no view).
    `hip-rocmlir-channels-last` sets it when every reader of the result is a
    convolution kernel that loads it channels-last.

    `input_nhwc` (same conditions, and C % 8 == 0) says the input is stored
    channels-last, [N, H, W, C]: the kernel loads the 8 channels of a tile
    position with one vector load. The values are those of the
    channels-first load. `hip-rocmlir-channels-last` sets it on a reader of
    a channels-last tensor (the load rule, winograd-load).

    `odd_class` allows the odd-class instance (a bias, K % 8 == 0, an odd H
    or W) for a conv whose input and output are channels-first; without it
    such a conv runs the general instance. A channels-last input or output
    with an odd H or W always runs an odd-class instance.

    `input_view` (a bias, a shape in the class, no residual, a channels-first
    output) says `input` is the source of a 2x view and the conv reads
    the view in place, without the view ever being stored: "d2s", the conv's
    input is the DepthToSpace (blocksize 2, DCR) of `input`
    [N, 4 C, H / 2, W / 2]; "up2", it is the nearest 2x upsample
    (`out[y, x] = in[y / 2, x / 2]`) of `input` [N, C, H / 2, W / 2]. The
    values are those of the conv on the stored view. `hip-winograd-conv` sets
    it (view-read). `getConvInputShape` is the conv input's [N, C, H, W].
    With "d2s", `input_nhwc` (C % 8 == 0) says the source is stored
    channels-last, [N, H / 2, W / 2, 4 C]: the 8 channels of a tile position
    are then one vector load. `hip-rocmlir-channels-last` sets it
    (winograd-view-load).

    An fp32 conv runs one kernel with no configuration, so only the epilogue
    attributes apply: every other attribute keeps its default (`waves` stays
    0), and the input needs no guard bytes. The shape must be one the kernel
    takes (`isF32Class`). A `residual` needs no bias.

    Attributes:
    - activation: "none", "relu" or "leaky_relu" (before the residual add)
    - alpha: the LeakyRelu slope (unused otherwise)
    - post_scale: the factor of act(conv + bias) before the residual add
    - post_activation, post_alpha: the activation after the residual add
    Both activations run as max(s, s * alpha), so a LeakyRelu slope must be at
    most 1.

    Example:
    ```mlir
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<1x64x72x84xf16>,
                                memref<64x64x3x3xf16>, memref<64xf16>)
                        outs(%y : memref<1x64x72x84xf16>)
                        {activation = "leaky_relu", alpha = 0.1 : f64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$weights,
    Optional<Hip_TensorOrMemRef>:$bias,
    Optional<Hip_TensorOrMemRef>:$residual,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<StrAttr, "\"none\"">:$activation,
    DefaultValuedAttr<F64Attr, "0.0">:$alpha,
    DefaultValuedAttr<I64Attr, "0">:$waves,
    DefaultValuedAttr<BoolAttr, "false">:$fold_at_end,
    DefaultValuedAttr<BoolAttr, "false">:$full_transform,
    DefaultValuedAttr<I64Attr, "0">:$input_guard_bytes,
    DefaultValuedAttr<BoolAttr, "false">:$shape_class,
    DefaultValuedAttr<F64Attr, "1.0">:$post_scale,
    DefaultValuedAttr<StrAttr, "\"none\"">:$post_activation,
    DefaultValuedAttr<F64Attr, "0.0">:$post_alpha,
    DefaultValuedAttr<BoolAttr, "false">:$output_nhwc,
    DefaultValuedAttr<BoolAttr, "false">:$input_nhwc,
    DefaultValuedAttr<StrAttr, "\"none\"">:$input_view,
    DefaultValuedAttr<BoolAttr, "false">:$odd_class
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $weights (`,` $bias^)? `:`
    type($input) `,` type($weights) (`,` type($bias)^)? `)`
    (`residual` `(` $residual^ `:` type($residual) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^ )?
  }];

  let hasVerifier = 1;

  // The op as hip-winograd-conv creates it: the epilogue set, the
  // configuration and the input guard left for the compiler.
  let builders = [
    OpBuilder<(ins "::mlir::TypeRange":$result_tensors, "::mlir::Value":$ctx,
                   "::mlir::Value":$input, "::mlir::Value":$weights,
                   "::mlir::Value":$bias, "::mlir::Value":$residual,
                   "::mlir::Value":$output, "::llvm::StringRef":$activation,
                   "double":$alpha, "double":$post_scale,
                   "::llvm::StringRef":$post_activation,
                   "double":$post_alpha), [{
      build($_builder, $_state, result_tensors, ctx, input, weights, bias,
            residual, output, $_builder.getStringAttr(activation),
            $_builder.getF64FloatAttr(alpha), /*waves=*/nullptr,
            /*fold_at_end=*/nullptr, /*full_transform=*/nullptr,
            /*input_guard_bytes=*/nullptr, /*shape_class=*/nullptr,
            $_builder.getF64FloatAttr(post_scale),
            $_builder.getStringAttr(post_activation),
            $_builder.getF64FloatAttr(post_alpha), /*output_nhwc=*/nullptr,
            /*input_nhwc=*/nullptr, /*input_view=*/nullptr,
            /*odd_class=*/nullptr);
    }]>
  ];

  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_winograd_conv", {});
    }

    /// The shape class of the residual instances: a bias, an even H and W
    /// and K a multiple of 8 (any C). Shared by hip-winograd-conv and the
    /// verifier; the runtime checks the same (hip_winograd_shape_class).
    static bool isResidualClass(bool hasBias, int64_t h, int64_t w,
                                int64_t k) {
      return hasBias && h % 2 == 0 && w % 2 == 0 && k % 8 == 0;
    }

    /// The class of the channels-last store and load instances: a bias and
    /// K a multiple of 8. An even H and W run the shape-class or residual
    /// instances, an odd H or W the odd-class ones (no residual, no view
    /// read: those need `isResidualClass`). The runtime checks the same
    /// (hip_winograd_shape_class, hip_winograd_odd_class).
    static bool isLayoutClass(bool hasBias, int64_t k) {
      return hasBias && k % 8 == 0;
    }

    /// The shapes the fp32 kernel takes: N = 1, C a multiple of 8, an even H
    /// and W, W at least 4 and H * W below 2^27 (any K). The kernel checks the
    /// same (hip_winograd_f23_conv_f32), and refuses C or K above 2^20 and a
    /// launch of 2^32 work items or more, which no model comes near. The
    /// division keeps the size check from overflowing.
    static bool isF32Class(int64_t n, int64_t c, int64_t h, int64_t w) {
      return n == 1 && c % 8 == 0 && h % 2 == 0 && w % 2 == 0 && w >= 4 &&
             h <= ((int64_t{1} << 27) - 1) / w;
    }

    /// Whether this is an fp32 conv, which has no configuration, layout or
    /// view form.
    bool isF32();

    /// The conv input's [N, C, H, W], however `input` stores it
    /// (`input_nhwc`) and whichever view of `input` it is (`input_view`).
    ::llvm::SmallVector<int64_t, 4> getConvInputShape();
  }];
}

// ===== hipBLASLt ops =========================================================

// Matmul reifies shapes from input dimensions in HipReifyResultShapesImpl.cpp.
// The generated type inference reads the destination type.
def Hip_MatmulOp : Hip_DpsOp_WithInfer<"matmul", "Output", [OpStateOpInterface]> {
  let summary = "Matrix multiplication (supports batched N-D x N-D)";
  let description = [{
    Performs matrix multiplication: output = A @ B
    Supports batched operation (leading dimensions are batch dimensions
    with NumPy-style broadcast).

    Uses destination-passing style: output buffer is provided as argument.

    Shape contract:
      A:      [..., M, K]
      B:      [..., K, N]
      output: [broadcast(A.batch, B.batch), M, N]

    `?` (kDynamic) is permitted on any dim and behaves as a wildcard for
    verification; `reifyResultShapes` lifts dynamic dims into `tensor.dim`
    / `memref.dim` of the corresponding operand. See
    [docs/design/hip-shape-inference.md](docs/design/hip-shape-inference.md)
    for the dim-source contract and the consuming pipeline.

    Optional `transA` / `transB` (0/1) apply a last-dimension swap on the
    corresponding operand before multiply — the compile-time fusion of
    `Transpose(perm=[..,r,r-2])` into MatMul for attention Q @ K^T. When
    unset they default to 0 (standard onnx.MatMul layout: A [...,M,K],
    B [...,K,N]).

    Example (2D):
    ```mlir
    hip.matmul(%ctx) ins(%A, %B : memref<128x4096xf32, 1>,
                                  memref<4096x1024xf32, 1>)
                     outs(%output : memref<128x1024xf32, 1>)
    ```

    Example (3D batched):
    ```mlir
    hip.matmul(%ctx) ins(%A, %B : memref<1x128x4096xf16, 1>,
                                  memref<4096x1024xf16, 1>)
                     outs(%output : memref<1x128x1024xf16, 1>)
    ```

    A, B and output share one element type, except that an f32 A and
    output may take an f16 or bf16 B: B's elements are widened to f32, as a
    weight kept in half precision multiplies f32 activations.

    `constant_b`: B is the same data for the whole session (a model's
    weight), so the runtime may keep what it derives from B (a narrower copy
    that holds the same values) with the op's state. Such a product of f32
    rows, and one of mixed element types, takes `wrap_dense_weight_matmul`,
    which reads a weight as stored for a few rows and otherwise makes
    hipBLASLt's call; f16 rows by a constant f16 B (an encoder's product,
    its rows' neighbours reading and writing f16) take hipBLASLt's f16
    product as any f16 hip.matmul does.

    ```mlir
    hip.matmul(%ctx) ins(%x, %w : memref<1x1x?x2048xf32>,
                                  memref<1x1x512x2048xbf16>)
                     outs(%y : memref<1x1x?x512xf32>) {transB = 1, constant_b}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$A,
    Hip_TensorOrMemRef:$B,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$transA,
    DefaultValuedAttr<I64Attr, "0">:$transB,
    UnitAttr:$constant_b
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $A `,` $B `:` type($A) `,` type($B) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // OpStateOpInterface: construct this matmul instance's per-session state
  // (MatmulState), which holds a shared_ptr to the device-wide hipBLASLt algo
  // table. No compile-time params — the table fills lazily per call. The
  // construct fn stores the state into op_states[slot] itself.
  let extraClassDeclaration = [{
    /// An f32 A by an f16 or bf16 B, whose elements are widened to f32.
    bool hasWidenedB() {
      ::mlir::Type a =
          ::llvm::cast<::mlir::ShapedType>(getA().getType()).getElementType();
      ::mlir::Type b =
          ::llvm::cast<::mlir::ShapedType>(getB().getType()).getElementType();
      return a.isF32() && (b.isF16() || b.isBF16());
    }
    /// A product by a dense weight (wrap_dense_weight_matmul): f32 rows by a
    /// constant B, or by one of half precision. (Half-precision rows by a
    /// half-precision B are hipBLASLt's product as they are.)
    bool isDenseWeightProduct() {
      return hasWidenedB() ||
             (getConstantB() && ::llvm::cast<::mlir::ShapedType>(getA().getType())
                                    .getElementType()
                                    .isF32());
    }
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_matmul",
          {});
    }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Quantized Operations
//===----------------------------------------------------------------------===//

def Hip_PackedMatmulOp : Hip_DpsOp_WithInfer<"matmul_packed", "Output", [OpStateOpInterface]> {
  let summary = "Matrix multiplication with a block-encoded right operand";
  let description = [{
    Computes Y[M,N] = A[M,K] * decode(B[N,row_bytes])^T. Each row of B
    contains complete blocks, including their quantization metadata. The
    encoding names a byte layout (for example, "q4_0" or "q4_K"); it does
    not select a frontend, kernel, or reduction order. Version 1 uses the
    GGUF block layouts listed in hip/Dialect/Hip/IR/BlockEncodings.h. K and
    N are static; M is positive and may be dynamic.
    For q4_0, group_size = 32 and row_bytes = (K / 32) * 18.

    The activation and destination independently have F16 or F32 storage.
    Storage alone does not permit narrowing operands or reassociating sums;
    `arithmetic` (`#hip.arithmetic<...>`) does:
      - absent or `exact`: decoded weights, products and sums at the wider
        of the two storage precisions, in order, rounded once to the
        destination's storage;
      - `f16_operands_f32_accumulate`: operands rounded to F16, products
        accumulated in F32, in order;
      - `f16_operands_f32_accumulate_reassoc`: the same, in any order.
    A backend compiles only the arithmetic it implements.
    The destination is fully overwritten. In tensor form the operation
    returns its destination type. In memref form it returns no value and
    the destination must not overlap either input.

    Execution: a compiler backend compiles the operation ahead of time and
    attaches `hip.packed.image` (an LLVM global holding a packed-matmul image,
    lib/Loom/Runtime/packed_matmul_image.fbs) and `hip.packed.grid` (a host
    function computing launch counts from M). The operation then lowers to a
    `wrap_packed_matmul` call; without both attributes it cannot be lowered.
  }];
  let arguments = (ins Hip_ContextType:$ctx, Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$packed, Hip_TensorOrMemRef:$output,
    StrAttr:$encoding, I64Attr:$encoding_version,
    I64Attr:$K, I64Attr:$N, I64Attr:$group_size,
    OptionalAttr<Hip_ArithmeticAttr>:$arithmetic);
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $packed `:` type($input) `,` type($packed) `)`
    `outs` `(` $output `:` type($output) `)` attr-dict (`:` type($result_tensors)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc, ::mlir::Value state, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(builder, loc, state, slot,
          "hipdnn_ep_op_state_construct_packed_matmul", {});
    }
  }];
  let hasVerifier = 1;
}

def Hip_MatMulNBitsOp : Hip_DpsOp_WithInfer<"matmul_nbits", "Output", [AttrSizedOperandSegments,
                                              OpStateOpInterface]> {
  let summary = "Quantized N-bit matrix multiplication (com.microsoft MatMulNBits)";
  let description = [{
    Performs matrix multiplication with N-bit quantized weights.
    Dequantizes packed int4/int8 weights using per-block scale factors,
    then computes Y = A @ dequantized_weight^T.

    Implements the com.microsoft MatMulNBits operator (inputs 3-6).

    Weight packing: B is stored as uint8 with shape (N, k_blocks, blob_size)
    where k_blocks = ceil(K / block_size), blob_size = block_size * bits / 8.
    For 4-bit: lower nibble = first value, upper nibble = second value.

    Dequantization: dequantized = (quantized - zero_point) * scale
    Default zero_point = 2^(bits-1) (= 8 for 4-bit).

    Optional inputs per spec:
      zero_points: per-block zero points for dequantization
      g_idx: GPTQ group ordering indices (deprecated)
      bias: output bias vector [N]

    `row_offset` (default 0) uses rows [row_offset, row_offset + N) of B,
    scales, zero_points and bias, so one weight can serve several GEMMs over
    disjoint row ranges (see MatMulNBitsSplitSlicedOutput). A nonzero offset
    needs static weight shapes with at least row_offset + N rows and no g_idx.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.matmul_nbits(%handle) ins(%A, %B, %scales :
        memref<1x128x2880xf16, 1>, memref<5120x90x16xui8, 1>,
        memref<5120x90xf16, 1>)
        outs(%output : memref<1x128x5120xf16, 1>)
        {K = 2880, N = 5120, bits = 4, block_size = 32, accuracy_level = 4}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$handle,
    Hip_TensorOrMemRef:$A,                      // activation [..., K]
    Hip_TensorOrMemRef:$B,                      // packed uint8 [N, k_blocks, blob_size]
    Hip_TensorOrMemRef:$scales,                 // dequant scales [N, k_blocks]
    Optional<Hip_TensorOrMemRef>:$zero_points,  // dequant zero points (optional)
    Optional<Hip_TensorOrMemRef>:$g_idx,        // GPTQ group indices (optional, deprecated)
    Optional<Hip_TensorOrMemRef>:$bias,         // output bias [N] (optional)
    Hip_TensorOrMemRef:$output,                 // result [..., N]
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$bits,
    I64Attr:$block_size,
    I64Attr:$accuracy_level,
    I64Attr:$zp_elem_size,  // zero_points element size: 1=uint8 packed, 2=fp16
    DefaultValuedAttr<I64Attr, "2">:$scale_elem_size, // scales element size in bytes: 2=fp16, 4=fp32
    DefaultValuedAttr<I64Attr, "0">:$row_offset // first weight row used
  );

  let assemblyFormat = [{
    `(` $handle `)` `ins` `(` $A `,` $B `,` $scales `:`
    type($A) `,` type($B) `,` type($scales) `)`
    (`zero_points` `(` $zero_points^ `:` type($zero_points) `)`)?
    (`g_idx` `(` $g_idx^ `:` type($g_idx) `)`)?
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;

  // OpStateOpInterface: construct this MatMulNBits instance's per-session
  // zero_points unpack cache (MatmulNbitsState). No compile-time params — the
  // cache fills lazily per call. The construct fn stores the state into
  // op_states[slot] itself.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_matmul_nbits", {});
    }
  }];
}

def Hip_MatMulNBitsHcPreMixOp : Hip_DpsOp_AutoReify<
    "matmul_nbits_hc_pre_mix", [OpStateOpInterface,
        DeclareOpInterfaceMethods<InferTypeOpInterface, ["inferReturnTypes"]>]> {
  let summary = "hip.matmul_nbits feeding the feature gate of hip.hyper_connection_pre_mix";
  let description = [{
    A `hip.matmul_nbits` without zero points, g_idx or bias whose only user
    is a flattened `hip.hyper_connection_pre_mix` with `gate_layout =
    "feature"` and `gate_sigmoid = 1`, as one op. With G = A @ dequant(B)^T
    of shape [..., N] and N = branches * hidden:

      output[r, h] = reduction_scale *
                     sum_c streams[r, c * hidden + h] * sigmoid(G[r, c * hidden + h])

    G and sigmoid(G) are rounded to the element type, as the unfused pair
    stores them. `streams` is [..., branches * hidden] and `output` is
    [..., hidden]. At prefill the runtime keeps G in registers (one WMMA
    kernel); otherwise it runs the two ops through a scratch buffer, so the
    op state is the `hip.matmul_nbits` one. Optional quant_outputs follow
    the contract of `hip.hyper_connection_pre_mix` for single-row decode.

    Example:
    ```mlir
    hip.matmul_nbits_hc_pre_mix(%handle)
        ins(%A, %B, %scales, %streams : memref<1x64x320xf16, 1>,
            memref<10240x10x16xui8, 1>, memref<10240x10xf16, 1>,
            memref<1x64x10240xf16, 1>)
        outs(%output : memref<1x64x2560xf16, 1>)
        {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64,
         branches = 4 : i64, hidden = 2560 : i64,
         reduction_scale = 2.500000e-01 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$handle,
    Hip_TensorOrMemRef:$A,
    Hip_TensorOrMemRef:$B,
    Hip_TensorOrMemRef:$scales,
    Hip_TensorOrMemRef:$streams,
    Hip_TensorOrMemRef:$output,
    Variadic<Hip_TensorOrMemRef>:$quant_outputs,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$bits,
    I64Attr:$block_size,
    DefaultValuedAttr<I64Attr, "2">:$scale_elem_size,
    I64Attr:$branches,
    I64Attr:$hidden,
    F32Attr:$reduction_scale,
    DefaultValuedAttr<I64Attr, "0">:$quant_block_size
  );

  let assemblyFormat = [{
    `(` $handle `)` `ins` `(` $A `,` $B `,` $scales `,` $streams `:`
    type($A) `,` type($B) `,` type($scales) `,` type($streams) `)`
    `outs` `(` $output `:` type($output) `)`
    (`quant_outs` `(` $quant_outputs^ `:` type($quant_outputs) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
  let extraClassDefinition = reifyClassDefinition # [{
    ::llvm::LogicalResult $cppClass::inferReturnTypes(
        ::mlir::MLIRContext *, ::std::optional<::mlir::Location>,
        ::mlir::ValueRange operands, ::mlir::DictionaryAttr attrs,
        ::mlir::PropertyRef props, ::mlir::RegionRange regions,
        ::llvm::SmallVectorImpl<::mlir::Type> &results) {
      $cppClass::Adaptor adaptor(operands, attrs, props, regions);
      if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(
              adaptor.getOutput().getType()))
        results.push_back(t);
      for (::mlir::Value q : adaptor.getQuantOutputs())
        if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(q.getType()))
          results.push_back(t);
      return ::mlir::success();
    }
  }];

  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_matmul_nbits", {});
    }
  }];
}

// ONNX MatMulNBits nibble order: low nibble is the first value, high nibble
// the second. The last dimension doubles and every other dimension stays.
// Bitsandbytes packing is the opposite order and is not this op.
def Hip_UnpackInt4Op : Hip_DpsOp_AutoReifyInfer<"unpack_int4"> {
  let summary = "Unpack low-nibble-first int4 bytes along the last dimension";
  let description = [{
    Each byte of `$packed` holds two unsigned 4-bit values, low nibble first.
    `[..., K/2]` becomes `[..., K]`. The values are zero-extended into the
    result element type, which is `ui8`.

    Example:
    ```mlir
    hip.unpack_int4(%ctx) ins(%packed : tensor<4x8xui8>)
        outs(%unpacked : tensor<4x16xui8>) : tensor<4x16xui8>
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$packed,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $packed `:` type($packed) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

// Bitsandbytes FP4/NF4 weight dequant. Output is row-major [N, K], the layout
// ONNX Runtime writes before a transposed GEMM. The first of each packed pair
// lives in the high nibble. This is not MXFP block-scaled matmul.
def Hip_DequantBnb4Op : Hip_DpsOp_AutoReifyInfer<"dequant_bnb4"> {
  let summary = "Dequantize com.microsoft MatMulBnb4 weights to [N, K] f32";
  let description = [{
    Unpacks a bitsandbytes 4-bit weight blob and multiplies each value by its
    block absmax. `quant_type` 0 is FP4 and 1 is NF4. The flat index `i` reads
    the high nibble of byte `i/2` when `i` is even and the low nibble when
    `i` is odd, then `output[i] = codebook[nibble] * absmax[i / block_size]`.
    The result is row-major `[N, K]`.

    Example:
    ```mlir
    hip.dequant_bnb4(%ctx) ins(%packed, %absmax :
        memref<16xui8, 1>, memref<2xf32, 1>)
        outs(%weight : memref<4x8xf32, 1>)
        {K = 8, N = 4, block_size = 16, quant_type = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$packed,
    Hip_TensorOrMemRef:$absmax,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$block_size,
    I64Attr:$quant_type
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $packed `,` $absmax `:`
    type($packed) `,` type($absmax) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_MatMulNBitsGroupOp : Hip_DpsOp_AutoReify<"matmul_nbits_group",
                                       /*traits=*/[AttrSizedOperandSegments,
                                                   OpStateOpInterface]> {
  let summary = "MatMulNBits projections that read the same activation";
  let description = [{
    Formed by fusion from 1-4 hip.matmul_nbits ops that share `A`, have no
    g_idx and no bias, and the same K, bits and block_size. `weights[i]` /
    `scales[i]` are the B / scales operands of the i-th original op and
    `N[i]` its output width. `zero_points` is empty for symmetric weights,
    or holds one zero_points operand per weight when every original op had
    one (`zp_elem_size = 1` for packed uint8 nibbles, `2` for fp16
    `[N_i, k_blocks]`).

    `epilogue` selects how the projections are written:
      0 (concat):   outputs[i] = A @ dequant(weights[i])^T, one output per
                    weight.
      1 (silu_mul): two weights with equal N and a single output,
                    outputs[0] = silu(A @ dequant(weights[0])^T)
                               * (A @ dequant(weights[1])^T).

    For a single activation row the runtime quantizes A once and computes
    every projection in one launch; other shapes run each projection
    through the MatMulNBits kernels.

    Optional `quantized(%a_quant, %a_scale)` names a quantized copy of A
    written by its producer (the quant_outputs of hip.skip_rms_norm,
    hip.hyper_connection_pre_mix or hip.hyper_connection_post_mix_norm). The runtime
    reads it instead of quantizing A whenever hip_norm_quant_supported()
    holds for A's shape, the same test the producer used to write it.

    Optional `row_offsets` (one per weight) makes member i read rows
    [row_offsets[i], row_offsets[i] + N[i]) of `weights[i]`, `scales[i]` and
    `zero_points[i]` instead of rows [0, N[i]). Several members may name the
    same weight: a projection whose output is only consumed in column slices
    becomes one member per slice, each writing its slice as a separate
    contiguous output.

    Example:
    ```mlir
    hip.matmul_nbits_group(%handle) ins(%A : memref<1x1x5120xf16, 1>)
        weights(%Bq, %Bk, %Bv : memref<5120x160x16xui8, 1>,
                memref<5120x160x16xui8, 1>, memref<5120x160x16xui8, 1>)
        scales(%Sq, %Sk, %Sv : memref<5120x160xf16, 1>,
               memref<5120x160xf16, 1>, memref<5120x160xf16, 1>)
        outs(%q, %k, %v : memref<1x1x5120xf16, 1>, memref<1x1x5120xf16, 1>,
             memref<1x1x5120xf16, 1>)
        {K = 5120, N = [5120, 5120, 5120], bits = 4, block_size = 32,
         accuracy_level = 4, epilogue = 0}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$handle,
    Hip_TensorOrMemRef:$A,                      // activation [..., K]
    Variadic<Hip_TensorOrMemRef>:$weights,      // packed uint8 [N_i, k_blocks, blob_size]
    Variadic<Hip_TensorOrMemRef>:$scales,       // dequant scales [N_i, k_blocks]
    Variadic<Hip_TensorOrMemRef>:$zero_points,  // zero points (none, or one per weight: packed uint8 or fp16)
    Optional<Hip_TensorOrMemRef>:$a_quant,      // int8 copy of A (optional)
    Optional<Hip_TensorOrMemRef>:$a_scale,      // its group scales (optional)
    Variadic<Hip_TensorOrMemRef>:$outputs,      // results [..., N_i] (silu_mul: one)
    I64Attr:$K,
    I64ArrayAttr:$N,
    I64Attr:$bits,
    I64Attr:$block_size,
    I64Attr:$accuracy_level,
    DefaultValuedAttr<I64Attr, "1">:$zp_elem_size,    // 1=packed uint8, 2=fp16
    DefaultValuedAttr<I64Attr, "2">:$scale_elem_size, // 2=fp16, 4=fp32
    DefaultValuedAttr<I64Attr, "0">:$epilogue,         // 0=concat, 1=silu_mul
    OptionalAttr<DenseI64ArrayAttr>:$row_offsets       // first weight row per member
  );

  let assemblyFormat = [{
    `(` $handle `)` `ins` `(` $A `:` type($A) `)`
    `weights` `(` $weights `:` type($weights) `)`
    `scales` `(` $scales `:` type($scales) `)`
    (`zero_points` `(` $zero_points^ `:` type($zero_points) `)`)?
    (`quantized` `(` $a_quant^ `,` $a_scale `:` type($a_quant) `,`
        type($a_scale) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;

  // Shares MatMulNBits' per-session state: its zero-point unpack cache serves
  // the grouped kernel, and the per-projection fallback goes through the same
  // entry point as hip.matmul_nbits.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_matmul_nbits", {});
    }
  }];
}

def Hip_QMoEOp : Hip_DpsOp_WithInfer<"qmoe", "Output", [AttrSizedOperandSegments]> {
  let summary = "Quantized Mixture-of-Experts (com.microsoft QMoE)";
  let description = [{
    Implements the com.microsoft QMoE operator (ONNX v1.25+ compatible): quantized
    Mixture-of-Experts with top-k expert routing and expert activation.

    Routes each token to its top-k experts, performs quantized linear
    projections (fc1 gate+up, fc2 down) per expert with 2-bit or 4-bit
    dequantization, applies the selected activation, and combines expert outputs.

    SwiGLU (swiglu_fusion=1, activation_type="swiglu", interleaved FC1 output):
      g, l = interleaved_split(fc1_out)
      G = clamp(g, max=swiglu_limit)
      L = clamp(l, -swiglu_limit, swiglu_limit)
      result = G * sigmoid(activation_alpha * G) * (L + activation_beta)

    GeGLU (swiglu_fusion=1, activation_type="geglu") uses the same
    interleaved gate/up layout and computes GELU_tanh(gate) * up. The
    activation_alpha, activation_beta and swiglu_limit attributes apply only
    to SwiGLU.
    Gemma decode rounds FC1, the activation and FC2 to FP16, then accumulates
    weighted expert outputs in ascending expert-ID order with FP16 rounding.
    Dense hip.geglu uses contiguous value/gate halves and exact erf GELU.

    relu2 formula (when swiglu_fusion=0 and activation_type="relu2", so fc1
    has no gate/linear split):
      result = relu(fc1_out)^2

    Weight packing follows MatMulNBits convention. The default zero point is
    half of the unsigned quantized range.

    Optional inputs per spec:
      fc1_experts_bias, fc2_experts_bias: bias vectors (optional)
      fc3_*: unfused SwiGLU second GEMM weights/scales/bias (optional)
      fc1/fc2/fc3_zero_points: per-block zero points (optional)
      router_weights: alternative aggregation weights (optional, ONNX v1.25+, takes precedence over router_probs)

    Routing (`routing_type`):
      "softmax" (default): experts are the top-k of softmax(router_probs);
        weights are those probabilities (or router_weights when present),
        renormalized over k when normalize_routing_weights=1.
      "sigmoid_bias": router_probs holds fp32 router logits. With
        s = sigmoid(router_probs), experts are the top-k of
        s + correction_bias (ties to the lower index), and the weights are
        s / (sum_k(s) + routing_norm_eps) * routed_scaling_factor (no sum
        when normalize_routing_weights=0). router_weights must be absent.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.qmoe(%handle) ins(%input, %router,
                           %fc1w, %fc1s, %fc2w, %fc2s :
        memref<1x128x2880xf16, 1>, memref<128x32xf16, 1>,
        memref<32x5760x1440xui8, 1>, memref<32x5760x90xf16, 1>,
        memref<32x2880x1440xui8, 1>, memref<32x2880x90xf16, 1>)
        fc1_bias(%fc1b : memref<32x5760xf16, 1>)
        fc2_bias(%fc2b : memref<32x2880xf16, 1>)
        outs(%output : memref<1x128x2880xf16, 1>)
        {expert_weight_bits = 4, k = 4, block_size = 32, ...}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$handle,
    Hip_TensorOrMemRef:$input,                  // [batch, seq, hidden]
    Hip_TensorOrMemRef:$router_probs,           // [num_tokens, num_experts]
    Hip_TensorOrMemRef:$fc1_experts_weights,    // [num_experts, fusion*inter, hidden/pack]
    Hip_TensorOrMemRef:$fc1_scales,             // [num_experts, fusion*inter, hidden/bs]
    Hip_TensorOrMemRef:$fc2_experts_weights,    // [num_experts, hidden, inter/pack]
    Hip_TensorOrMemRef:$fc2_scales,             // [num_experts, hidden, inter/bs]
    Optional<Hip_TensorOrMemRef>:$fc1_experts_bias,       // [num_experts, fusion*inter]
    Optional<Hip_TensorOrMemRef>:$fc2_experts_bias,       // [num_experts, hidden]
    Optional<Hip_TensorOrMemRef>:$fc3_experts_weights,    // [num_experts, inter, hidden/pack]
    Optional<Hip_TensorOrMemRef>:$fc3_scales,             // [num_experts, inter, hidden/bs]
    Optional<Hip_TensorOrMemRef>:$fc3_experts_bias,       // [num_experts, inter]
    Optional<Hip_TensorOrMemRef>:$fc1_zero_points,        // fc1 dequant zero points
    Optional<Hip_TensorOrMemRef>:$fc2_zero_points,        // fc2 dequant zero points
    Optional<Hip_TensorOrMemRef>:$fc3_zero_points,        // fc3 dequant zero points
    Optional<Hip_TensorOrMemRef>:$router_weights,         // [num_tokens, num_experts] alternative routing weights (ONNX v1.25+)
    Optional<Hip_TensorOrMemRef>:$correction_bias,        // [num_experts] fp32, sigmoid_bias routing only
    Hip_TensorOrMemRef:$output,                 // DPS init [batch, seq, hidden]
    I64Attr:$expert_weight_bits,
    I64Attr:$k,
    I64Attr:$block_size,
    I64Attr:$normalize_routing_weights,
    I64Attr:$swiglu_fusion,
    I64Attr:$use_sparse_mixer,
    F32Attr:$activation_alpha,
    F32Attr:$activation_beta,
    F32Attr:$swiglu_limit,
    StrAttr:$activation_type,
    DefaultValuedStrAttr<StrAttr, "softmax">:$routing_type,
    DefaultValuedAttr<F32Attr, "1.0f">:$routed_scaling_factor,
    DefaultValuedAttr<F32Attr, "0.0f">:$routing_norm_eps
  );
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// True for the fc1 / fc2 weights, scales, and bias operands, whose
    /// leading dimension indexes the expert.
    bool isExpertOperand(::mlir::OpOperand &operand);
  }];

  let assemblyFormat = [{
    `(` $handle `)` `ins` `(`
        $input `,` $router_probs `,`
        $fc1_experts_weights `,` $fc1_scales `,`
        $fc2_experts_weights `,` $fc2_scales `:`
        type($input) `,` type($router_probs) `,`
        type($fc1_experts_weights) `,` type($fc1_scales) `,`
        type($fc2_experts_weights) `,` type($fc2_scales)
    `)`
    (`fc1_bias` `(` $fc1_experts_bias^ `:` type($fc1_experts_bias) `)`)?
    (`fc2_bias` `(` $fc2_experts_bias^ `:` type($fc2_experts_bias) `)`)?
    (`fc3_weights` `(` $fc3_experts_weights^ `:` type($fc3_experts_weights) `)`)?
    (`fc3_scales` `(` $fc3_scales^ `:` type($fc3_scales) `)`)?
    (`fc3_bias` `(` $fc3_experts_bias^ `:` type($fc3_experts_bias) `)`)?
    (`fc1_zero_points` `(` $fc1_zero_points^ `:` type($fc1_zero_points) `)`)?
    (`fc2_zero_points` `(` $fc2_zero_points^ `:` type($fc2_zero_points) `)`)?
    (`fc3_zero_points` `(` $fc3_zero_points^ `:` type($fc3_zero_points) `)`)?
    (`router_weights` `(` $router_weights^ `:` type($router_weights) `)`)?
    (`correction_bias` `(` $correction_bias^ `:` type($correction_bias) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_QMoEAmdOp : Hip_DpsOp_WithInfer<"qmoe_amd"> {
    let summary = "Latent Mixture-of-Experts (com.amd QMoE)";
  let description = [{
    Implements the com.amd QMoE operator: a latent-space Mixture-of-Experts
    block with sigmoid + correction-bias routing, a shared expert, and
    squared-ReLU ("relu2") activation. Distinct from the com.microsoft QMoE
    operator (`hip.qmoe`): different routing, activation, and a mandatory
    latent projection + shared-expert branch.

    Routing (per token, over `num_experts` derived from
    `fc1_experts_weights`'s leading dim):
      logits = hidden_states @ router_weight        (dense fp16, unquantized)
      probs  = sigmoid(logits)
      sel    = top_k(probs + correction_bias, k)     // select on biased score
      w      = probs[sel]                            // weight on raw prob
      w      = w / (sum(w) + eps)                    // if normalize_routing_weights
      w      = w * routed_scaling_factor

    Latent + expert computation (per token, `h` in the `latent_size`-dim
    compressed space):
      h   = dequant(fc1_latent_weights) @ hidden_states       // hidden -> latent
      acc = sum_{j,e in sel} w[j] * (
              dequant(fc2_experts_weights[e]) @ relu2(
                dequant(fc1_experts_weights[e]) @ h))          // latent -> latent
      y   = dequant(fc2_latent_weights) @ acc                  // latent -> hidden

    Shared expert (runs for every token, independent of routing):
      s = dequant(shared_fc2_weights) @ relu2(
            dequant(shared_fc1_weights) @ hidden_states)        // hidden -> hidden

    Output: moe_out = y + s. The caller adds the block's residual separately.

    Weight packing follows MatMulNBits convention (same as `hip.qmoe`):
    uint8 packed int4, dequantized = (quantized - 8) * scale, no zero_points
    input (always symmetric zero-point 8 for this op).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.qmoe_amd(%handle) ins(
        %hidden_states,
        %fc1_experts_weights, %fc1_experts_scales,
        %fc2_experts_weights, %fc2_experts_scales,
        %fc1_latent_weights, %fc1_latent_scales,
        %fc2_latent_weights, %fc2_latent_scales,
        %shared_fc1_weights, %shared_fc1_scales,
        %shared_fc2_weights, %shared_fc2_scales,
        %router_weight, %correction_bias :
        memref<1x128x4096xf16, 1>,
        memref<512x2688x16x16xui8, 1>, memref<512x2688x16xf16, 1>,
        memref<512x1024x84x16xui8, 1>, memref<512x1024x84xf16, 1>,
        memref<1024x128x16xui8, 1>, memref<1024x128xf16, 1>,
        memref<4096x32x16xui8, 1>, memref<4096x32xf16, 1>,
        memref<5376x128x16xui8, 1>, memref<5376x128xf16, 1>,
        memref<4096x168x16xui8, 1>, memref<4096x168xf16, 1>,
        memref<4096x512xf16, 1>, memref<512xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {k = 22, expert_weight_bits = 4, block_size = 32,
         normalize_routing_weights = 1, use_correction_bias = 1,
         routed_scaling_factor = 5.0, activation_type = "relu2",
         routing_type = "sigmoid"}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$handle,
    Hip_TensorOrMemRef:$hidden_states,          // [batch, seq, hidden]
    Hip_TensorOrMemRef:$fc1_experts_weights,    // [num_experts, moe_inter, latent/pack]
    Hip_TensorOrMemRef:$fc1_experts_scales,     // [num_experts, moe_inter, latent/bs]
    Hip_TensorOrMemRef:$fc2_experts_weights,    // [num_experts, latent, moe_inter/pack]
    Hip_TensorOrMemRef:$fc2_experts_scales,     // [num_experts, latent, moe_inter/bs]
    Hip_TensorOrMemRef:$fc1_latent_weights,     // [latent, hidden/pack]
    Hip_TensorOrMemRef:$fc1_latent_scales,      // [latent, hidden/bs] (or flattened)
    Hip_TensorOrMemRef:$fc2_latent_weights,     // [hidden, latent/pack]
    Hip_TensorOrMemRef:$fc2_latent_scales,      // [hidden, latent/bs] (or flattened)
    Hip_TensorOrMemRef:$shared_fc1_weights,     // [shared_inter, hidden/pack]
    Hip_TensorOrMemRef:$shared_fc1_scales,      // [shared_inter, hidden/bs] (or flattened)
    Hip_TensorOrMemRef:$shared_fc2_weights,     // [hidden, shared_inter/pack]
    Hip_TensorOrMemRef:$shared_fc2_scales,      // [hidden, shared_inter/bs] (or flattened)
    Hip_TensorOrMemRef:$router_weight,          // [hidden, num_experts], not quantized
    Hip_TensorOrMemRef:$correction_bias,        // [num_experts]
    Hip_TensorOrMemRef:$output,                 // DPS init [batch, seq, hidden]
    I64Attr:$k,
    I64Attr:$expert_weight_bits,
    I64Attr:$block_size,
    I64Attr:$normalize_routing_weights,
    I64Attr:$use_correction_bias,
    F32Attr:$routed_scaling_factor,
    StrAttr:$activation_type,
    StrAttr:$routing_type
  );

  let assemblyFormat = [{
    `(` $handle `)` `ins` `(`
        $hidden_states `,`
        $fc1_experts_weights `,` $fc1_experts_scales `,`
        $fc2_experts_weights `,` $fc2_experts_scales `,`
        $fc1_latent_weights `,` $fc1_latent_scales `,`
        $fc2_latent_weights `,` $fc2_latent_scales `,`
        $shared_fc1_weights `,` $shared_fc1_scales `,`
        $shared_fc2_weights `,` $shared_fc2_scales `,`
        $router_weight `,` $correction_bias `:`
        type($hidden_states) `,`
        type($fc1_experts_weights) `,` type($fc1_experts_scales) `,`
        type($fc2_experts_weights) `,` type($fc2_experts_scales) `,`
        type($fc1_latent_weights) `,` type($fc1_latent_scales) `,`
        type($fc2_latent_weights) `,` type($fc2_latent_scales) `,`
        type($shared_fc1_weights) `,` type($shared_fc1_scales) `,`
        type($shared_fc2_weights) `,` type($shared_fc2_scales) `,`
        type($router_weight) `,` type($correction_bias)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_GatherBlockQuantizedOp : Hip_DpsOp_AutoReify<"gather_block_quantized"> {
  let summary = "Gather + block-wise dequantize "
                "(com.microsoft GatherBlockQuantized)";
  let description = [{
    Implements the com.microsoft GatherBlockQuantized operator: gather rows
    from a block-wise quantized constant `data` along `gather_axis` using
    integer `indices`, and dequantize the gathered rows using per-block
    `scales` and optional `zero_points`.

    `data` is a constant tensor of rank `r >= 1` quantized along
    `quantize_axis` with the given `block_size`. For 4-bit, two values are
    packed per byte (low nibble first, high nibble second); for 8-bit one
    value per byte. `scales` (and `zero_points`, when present) share the
    layout of `data` except along `quantize_axis`, where their extent is
    `data.shape[quantize_axis] / block_size`. When `zero_points` is absent,
    the default is `0` for int4/uint4 and `2^(bits-1)` for uint8.

    `f8E4M3FN` data holds one float8 value per byte and is dequantized as
    `float(data) * scale` with no `zero_points`; `bits` is 8. Its `scales`
    may have extent 1 on any axis other than `quantize_axis`, broadcasting
    along that axis, and extent `ceil(data.shape[quantize_axis] / block_size)`
    on `quantize_axis`.

    Output rank is `q + (r - 1)` where `q = rank(indices)`. Element type of
    `output` matches `scales` (T2: f32 / f16 / bf16). For uint8 `data`,
    `gather_axis` must be 0.

    Optional unit attribute `unsigned_quant_storage`: set when
    convert-onnx-to-hip identifies UINT4/UINT8
    packed byte storage (MLIR cannot represent ui4). Lowering passes
    HIPDNN_EP_DATATYPE_UINT8 to the runtime instead of the signless-i8 default
    (INT8 / signed int4). Absent for signed INT4 or explicit ui8/i8 storage.

    Uses destination-passing style: the `output` buffer is provided as an
    argument. The runtime is responsible for fetching the per-element
    quantized value (handling sub-byte unpacking when `bits == 4`),
    dequantizing it via `(q - zp) * scale`, and writing the result.

    Example:
    ```mlir
    hip.gather_block_quantized(%ctx)
        ins(%data, %indices, %scales :
            memref<2048x96xui8, 1>,
            memref<8xi64, 1>,
            memref<2048x12xf16, 1>)
        zero_points(%zp : memref<2048x12xui8, 1>)
        outs(%out : memref<8x96xf16, 1>)
        {bits = 4, block_size = 16, gather_axis = 0, quantize_axis = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,                   // packed quantized weights
    Hip_TensorOrMemRef:$indices,                // i32/i64 indices
    Hip_TensorOrMemRef:$scales,                 // dequant scales (T2)
    Optional<Hip_TensorOrMemRef>:$zero_points,  // dequant zero points
    Hip_TensorOrMemRef:$output,                 // DPS init / dequantized output
    I64Attr:$bits,
    I64Attr:$block_size,
    I64Attr:$gather_axis,
    I64Attr:$quantize_axis,
    UnitAttr:$unsigned_quant_storage
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `,` $scales `:`
        type($data) `,` type($indices) `,` type($scales) `)`
    (`zero_points` `(` $zero_points^ `:` type($zero_points) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

// ===== MIOpen ops ============================================================

def Hip_RmsNormOp : Hip_DpsOp_WithInfer<"rms_norm", "Output"> {
  let summary = "RMS normalization";
  let description = [{
    Applies simplified (RMS) layer normalization.

    Formula: output = input / sqrt(mean(input^2) + epsilon) * scale

    Math is FP32. Input, scale and output may each be f16 or f32 (the
    hip-fold-layer-norm cast folds produce such mixes); the result is rounded
    to the output element type once.

    With `round_steps` the result has the bits of the separate fp32 ops
    (square, hip.reduce_mean, add, hip.sqrt, hip.reciprocal, mul), each of
    which rounds. hip-fold-layer-norm sets it when it folds such a chain. The
    normalized width must then be above 32 and below 8192.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.rms_norm(%ctx)
        ins(%input, %scale : memref<1x128x4096xf16, 1>, memref<4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
    ```

    Supports dynamic shapes:
    ```mlir
    hip.rms_norm(%ctx)
        ins(%input, %scale : memref<?x?xf16, 1>, memref<?xf16, 1>)
        outs(%output : memref<?x?xf16, 1>)
        {axis = -1 : i64, epsilon = 1.0e-05 : f32, stash_type = 1 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Hip_TensorOrMemRef:$output,
    I64Attr:$axis,
    F32Attr:$epsilon,
    I64Attr:$stash_type,
    UnitAttr:$round_steps
  );

  // result_tensors inherited from Hip_DpsOp
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $scale `:` type($input) `,` type($scale) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_LayerNormOp : Hip_DpsOp_AutoReify<"layer_norm", [AttrSizedOperandSegments]> {
  let summary = "Standard layer normalization (ONNX LayerNormalization opset 17)";
  let description = [{
    Full ONNX LayerNormalization (opset 17+) with mean subtraction and an
    optional bias term, fused into a single runtime call.

    Stage 1 (in stash_type precision):
      Mean       = ReduceMean(X, axes=[axis ... rank-1])
      D          = X - Mean
      Var        = ReduceMean(D * D, axes=[axis ... rank-1])
      InvStdDev  = 1 / sqrt(Var + epsilon)
      Normalized = D * InvStdDev   (cast back to T)

    Stage 2 (in T precision):
      NormalizedScaled = Normalized * Scale
      Y                = NormalizedScaled + B   (only when B is present)

    Inputs (2-3, MS spec order):
      input  (required, T) - N-D tensor to normalize
      scale  (required, T) - unidirectional broadcastable scale
      bias   (optional, T) - unidirectional broadcastable bias

    DPS output buffers (1-3, Variadic outputs):
      outputs[0] = output     (required, T) - normalized result, same shape as input
      outputs[1] = mean       (optional, U) - saved mean (training-only)
      outputs[2] = inv_std    (optional, U) - saved inverse standard deviation
                                              (training-only)

    Attributes:
      axis       - first normalization dimension (negative = from rank-1, default -1)
      epsilon    - small value added to variance (default 1e-5)
      stash_type - internal computation precision (1 = float, default)

    The runtime treats all dims < axis as the "row" dimension and all dims >= axis
    as the "feature" dimension being normalized. mean / inv_std outputs may be
    nullptr in the runtime call when the corresponding optional output buffer
    is omitted.

    Example (inference, output only):
    ```mlir
    hip.layer_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<1x128x4096xf16, 1>, memref<4096xf16, 1>, memref<4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
    ```

    Example (training, all 3 outputs, no bias):
    ```mlir
    hip.layer_norm(%ctx)
        ins(%input, %scale :
            memref<1x128x4096xf16, 1>, memref<4096xf16, 1>)
        outs(%output, %mean, %inv_std :
            memref<1x128x4096xf16, 1>,
            memref<1x128x1xf32, 1>, memref<1x128x1xf32, 1>)
        {axis = -1 : i64, epsilon = 1.0e-05 : f32, stash_type = 1 : i64}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,

    // ONNX spec inputs 1-2 (required)
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,

    // ONNX spec input 3 (optional)
    Optional<Hip_TensorOrMemRef>:$bias,

    // DPS output buffers (1-3): [output] | [output, mean] | [output, mean, inv_std]
    Variadic<Hip_TensorOrMemRef>:$outputs,

    // Attributes (mirror ONNX LayerNormalization)
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<F32Attr, "9.99999974E-6">:$epsilon,
    DefaultValuedAttr<I64Attr, "1">:$stash_type
  ), Hip_QdqIoAttrs);

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $scale
        ( `,` $bias^ )?
        `:` type($input) `,` type($scale)
        ( `,` type($bias)^ )?
    `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_InstanceNormOp : Hip_DpsOp_AutoReifyInfer<"instance_norm"> {
  let summary = "ONNX InstanceNormalization (per-instance per-channel mean/var)";
  let description = [{
    Carries out instance normalization as described in
    https://arxiv.org/abs/1607.08022 / ONNX InstanceNormalization:

      y = scale * (x - mean) / sqrt(variance + epsilon) + B

    Mean and variance are computed over the spatial axes of each (N, C)
    slice. Input rank is at least 3: (N, C, D1, ..., Dn). Scale and B are
    1-D tensors of length C.

    Example:
    ```mlir
    hip.instance_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<2x3x8x8xf32, 1>, memref<3xf32, 1>, memref<3xf32, 1>)
        outs(%output : memref<2x3x8x8xf32, 1>)
        {epsilon = 1.000000e-05 : f32}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Hip_TensorOrMemRef:$bias,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F32Attr, "1.000000e-05">:$epsilon
  ), Hip_QdqIoAttrs);

  // The float form, without the qdq_* attributes.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$input,
                   "::mlir::Value":$scale, "::mlir::Value":$bias,
                   "::mlir::Value":$output, "::mlir::FloatAttr":$epsilon), [{
      build($_builder, $_state, ctx, input, scale, bias, output, epsilon,
            ::mlir::FloatAttr(), ::mlir::IntegerAttr(), ::mlir::FloatAttr(),
            ::mlir::IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $scale `,` $bias `:`
        type($input) `,` type($scale) `,` type($bias)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_BatchNormOp : Hip_DpsOp_AutoReifyInfer<"batch_norm"> {
  let summary = "ONNX BatchNormalization inference (supplied per-channel mean/var)";
  let description = [{
    Inference form of ONNX BatchNormalization
    (https://arxiv.org/abs/1502.03167):

      y = scale * (x - mean) / sqrt(variance + epsilon) + B

    Mean and variance are the supplied per-channel vectors, not reduced from
    the input. Input rank is at least 2: (N, C, D1, ..., Dn). Rank 2 has a
    spatial extent of 1. Scale, B, mean, and variance are 1-D tensors of
    length C. Training mode is not represented by this op.

    Example:
    ```mlir
    hip.batch_norm(%ctx)
        ins(%input, %scale, %bias, %mean, %variance :
            memref<1x4x1x1xf16, 1>, memref<4xf16, 1>, memref<4xf16, 1>,
            memref<4xf16, 1>, memref<4xf16, 1>)
        outs(%output : memref<1x4x1x1xf16, 1>)
        {epsilon = 1.001000e-05 : f32}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Hip_TensorOrMemRef:$bias,
    Hip_TensorOrMemRef:$mean,
    Hip_TensorOrMemRef:$variance,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F32Attr, "1.000000e-05">:$epsilon
  ), Hip_QdqIoAttrs);

  // The float form, without the qdq_* attributes, with the result type
  // inferred or given.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$input,
                   "::mlir::Value":$scale, "::mlir::Value":$bias,
                   "::mlir::Value":$mean, "::mlir::Value":$variance,
                   "::mlir::Value":$output, "::mlir::FloatAttr":$epsilon), [{
      build($_builder, $_state, ctx, input, scale, bias, mean, variance,
            output, epsilon, ::mlir::FloatAttr(), ::mlir::IntegerAttr(),
            ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::mlir::Value":$ctx,
                   "::mlir::Value":$input, "::mlir::Value":$scale,
                   "::mlir::Value":$bias, "::mlir::Value":$mean,
                   "::mlir::Value":$variance, "::mlir::Value":$output,
                   "::mlir::FloatAttr":$epsilon), [{
      build($_builder, $_state, resultTypes, ctx, input, scale, bias, mean,
            variance, output, epsilon, ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $scale `,` $bias `,` $mean `,` $variance `:`
        type($input) `,` type($scale) `,` type($bias) `,`
        type($mean) `,` type($variance)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_GroupNormOp : Hip_DpsOp_AutoReifyInfer<"group_norm"> {
  let summary = "Group normalization with a fused residual and activation";
  let description = [{
    Group normalization (the `com.microsoft` GroupNorm contrib operator, and
    InstanceNormalization with `groups` equal to C) with an optional
    epilogue:

      y = act(gamma * (x - mean) / sqrt(variance + epsilon) + beta + residual)

    Channels are split into `groups` equal groups. Mean and variance are
    computed over each (N, group) slice. `gamma` and `beta` are per-channel
    and length C. `channels_last` 0 is NCHW (channel axis 1); 1 is NHWC
    (channel axis rank-1).

    `residual`, when present, has the element type and the runtime shape of
    `input`; it is read with the output's offsets. Its type has a shape
    compatible with the input's, and either may hold a static extent where
    the other's is dynamic. `activation` 0 is none, 1 SiLU, 2 ReLU,
    3 LeakyReLU with slope `alpha`.

    A residual and a LeakyReLU stand for a separate Add and LeakyRelu, so the
    value is rounded to the element type where those ops read a stored
    tensor: the norm before the residual is added, and the sum before the
    LeakyReLU slope.

    With the `qdq_*` attributes (quantized I/O) the op has no residual and
    its activation is none or SiLU.

    ReLU is `hip.max(y, +0)` with the operands in that order: a NaN or -0 `y`
    gives +0. `alpha` is an f32 for every element type, where
    `hip.leaky_relu` multiplies f64 elements by an f64 slope; `leakyReluAlpha`
    gives the `alpha` of a slope this op applies as `hip.leaky_relu` does.

    Example:
    ```mlir
    hip.group_norm(%ctx)
        ins(%input, %scale, %bias :
            memref<1x8x4x4xf32, 1>, memref<8xf32, 1>, memref<8xf32, 1>)
        residual(%r : memref<1x8x4x4xf32, 1>)
        outs(%output : memref<1x8x4x4xf32, 1>)
        {activation = 2 : i64, channels_last = 0 : i64,
         epsilon = 1.000000e-05 : f32, groups = 4 : i64}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Hip_TensorOrMemRef:$bias,
    Optional<Hip_TensorOrMemRef>:$residual,
    Hip_TensorOrMemRef:$output,
    I64Attr:$groups,
    DefaultValuedAttr<I64Attr, "0">:$activation,
    DefaultValuedAttr<I64Attr, "1">:$channels_last,
    DefaultValuedAttr<F32Attr, "1.000000e-05">:$epsilon,
    DefaultValuedAttr<F32Attr, "0.01">:$alpha
  ), Hip_QdqIoAttrs);

  // The float form, without the qdq_* attributes.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$input,
                   "::mlir::Value":$scale, "::mlir::Value":$bias,
                   "::mlir::Value":$residual, "::mlir::Value":$output,
                   "::mlir::IntegerAttr":$groups,
                   "::mlir::IntegerAttr":$activation,
                   "::mlir::IntegerAttr":$channels_last,
                   "::mlir::FloatAttr":$epsilon,
                   "::mlir::FloatAttr":$alpha), [{
      build($_builder, $_state, ctx, input, scale, bias, residual, output,
            groups, activation, channels_last, epsilon, alpha,
            ::mlir::FloatAttr(), ::mlir::IntegerAttr(), ::mlir::FloatAttr(),
            ::mlir::IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $scale `,` $bias `:`
        type($input) `,` type($scale) `,` type($bias)
    `)`
    (`residual` `(` $residual^ `:` type($residual) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let extraClassDeclaration = [{
    /// The `alpha` with which activation 3 equals a hip.leaky_relu of
    /// `slope` over `elementType`, or nullopt when there is none: an f64
    /// slope that is not an f32 value, over f64 elements.
    static ::std::optional<float> leakyReluAlpha(::mlir::Type elementType,
                                                 double slope);
  }];
  let hasVerifier = 1;
}

def Hip_GatedRmsNormOp : Hip_DpsOp_AutoReifyInfer<"gated_rms_norm"> {
  let summary = "com.microsoft GatedRMSNorm (RMS norm times an activated gate)";
  let description = [{
    Gated RMS normalization from the `com.microsoft` contrib operator:

      y = x * rsqrt(mean(x^2) + epsilon) * scale * act(gate)

    `scale` is 1-D of length C. The input's last dimension is a multiple of
    C and every C consecutive elements form one normalized group. `gate` has
    the input's shape. `activation` is `silu` (act(z) = z * sigmoid(z)) or
    `sigmoid`. Math is FP32 and the result is rounded to the output element
    type once. Input, scale, gate and output may each be f16 or f32.

    Example:
    ```mlir
    hip.gated_rms_norm(%ctx)
        ins(%input, %scale, %gate :
            memref<1x1x6144xf16, 1>, memref<128xf16, 1>, memref<1x1x6144xf16, 1>)
        outs(%output : memref<1x1x6144xf16, 1>)
        {activation = "sigmoid", epsilon = 9.99999997E-7 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$output,
    StrAttr:$activation,
    F32Attr:$epsilon
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $scale `,` $gate `:`
        type($input) `,` type($scale) `,` type($gate)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_EngramGateOp : Hip_DpsOp_AutoReify<"engram_gate", [AttrSizedOperandSegments]> {
  let summary = "com.microsoft EngramGate (similarity-gated engram value)";
  let description = [{
    Engram gate from the `com.microsoft` contrib operator. `key` and `query`
    are (B, S, hc, H), `value` is (B, S, H) and the three scales are (hc, H).
    For each (b, s, g) row, in FP32:

      dot  = sum(key * key_norm_scale[g] * query * query_norm_scale[g])
             * rsqrt(mean(key^2) + eps) * rsqrt(mean(query^2) + eps) / sqrt(H)
      gate = sigmoid(dot == 0 ? 0 : sign(dot) * sqrt(max(|dot|, 1e-6)))
      outputs[0] = round_T(gate * value[b, s])

    The optional outputs[1] is the RMS norm of the rounded outputs[0] scaled
    by `conv_norm_scale[g]`, which it requires.

    Example:
    ```mlir
    hip.engram_gate(%ctx)
        ins(%key, %query, %value, %kscale, %qscale, %cscale :
            memref<1x1x4x2560xf16, 1>, memref<1x1x4x2560xf16, 1>,
            memref<1x1x2560xf16, 1>, memref<4x2560xf16, 1>,
            memref<4x2560xf16, 1>, memref<4x2560xf16, 1>)
        outs(%out, %normed : memref<1x1x4x2560xf16, 1>,
                             memref<1x1x4x2560xf16, 1>)
        {epsilon = 9.99999997E-7 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$key,
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$value,
    Hip_TensorOrMemRef:$key_norm_scale,
    Hip_TensorOrMemRef:$query_norm_scale,
    Optional<Hip_TensorOrMemRef>:$conv_norm_scale,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    F32Attr:$epsilon
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $key `,` $query `,` $value `,` $key_norm_scale `,` $query_norm_scale
        ( `,` $conv_norm_scale^ )?
        `:` type($key) `,` type($query) `,` type($value) `,`
        type($key_norm_scale) `,` type($query_norm_scale)
        ( `,` type($conv_norm_scale)^ )?
    `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_HyperConnectionPreMixOp :
    Hip_DpsOp<"hyper_connection_pre_mix", [
        DeclareOpInterfaceMethods<InferTypeOpInterface, ["inferReturnTypes"]>
    ]> {
  let summary = "com.microsoft HyperConnectionPreMix";
  let description = [{
    Reduces C streams to one feature tensor. `gate_sigmoid` 0 multiplies the
    gate as given. `gate_sigmoid` 1 applies Sigmoid first and rounds that
    result to the element type before the product, matching a separate
    Sigmoid node. In FP32:

      Y[row, h] = reduction_scale * sum_c X[row, c, h] * pre_mix_gate[row, c, h]

    `flattened` 1 stores streams as (..., C * H) with `branches` == C.
    `flattened` 0 stores them as (..., C, H). `gate_layout` is `feature`
    when the gate is (..., C, H) or flattened (..., C * H), and `branch`
    when it is (..., C) or (..., C, 1). The product is accumulated in FP32
    and rounded to the element type once. f16 and f32 only.

    Optional quantized copy of `output` (0 or 2 buffers in `quant_outputs`),
    attached by fusion when the output feeds hip.matmul_nbits_group, with the
    layout and contract of hip.skip_rms_norm's quant_outputs. One buffer
    instead holds the F32 output as Q8_1 blocks (hip.quantize_q8_1's, rows of
    `hidden` values), attached when it feeds a packed projection.

    Example:
    ```mlir
    hip.hyper_connection_pre_mix(%ctx)
        ins(%streams, %pre_mix : memref<1x4x10240xf16, 1>, memref<1x4x10240xf16, 1>)
        outs(%output : memref<1x4x2560xf16, 1>)
        {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature",
         hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$streams,
    Hip_TensorOrMemRef:$pre_mix,
    Hip_TensorOrMemRef:$output,
    // Optional quantized output: [] or [a_quant, a_scale]
    Variadic<Hip_TensorOrMemRef>:$quant_outputs,
    I64Attr:$branches,
    I64Attr:$hidden,
    I64Attr:$flattened,
    StrAttr:$gate_layout,
    F32Attr:$reduction_scale,
    DefaultValuedAttr<I64Attr, "0">:$gate_sigmoid,
    DefaultValuedAttr<I64Attr, "0">:$quant_block_size
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $streams `,` $pre_mix `:` type($streams) `,` type($pre_mix)
    `)`
    `outs` `(` $output `:` type($output) `)`
    (`quant_outs` `(` $quant_outputs^ `:` type($quant_outputs) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;

  // Results follow the inits: output, then the quantized copy if present.
  let extraClassDefinition = [{
    ::mlir::LogicalResult $cppClass::reifyResultShapes(
        ::mlir::OpBuilder &b,
        ::mlir::ReifiedRankedShapedTypeDims &reified) {
      return ::llvm::cast<::mlir::hip::HipDpsOp>(getOperation())
          .reifyResultShapes(b, reified);
    }
    ::llvm::LogicalResult $cppClass::inferReturnTypes(
        ::mlir::MLIRContext *, ::std::optional<::mlir::Location>,
        ::mlir::ValueRange operands, ::mlir::DictionaryAttr attrs,
        ::mlir::PropertyRef props, ::mlir::RegionRange regions,
        ::llvm::SmallVectorImpl<::mlir::Type> &results) {
      $cppClass::Adaptor adaptor(operands, attrs, props, regions);
      if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(
              adaptor.getOutput().getType()))
        results.push_back(t);
      for (::mlir::Value q : adaptor.getQuantOutputs())
        if (auto t = ::llvm::dyn_cast<::mlir::RankedTensorType>(q.getType()))
          results.push_back(t);
      return ::mlir::success();
    }
  }];
}

def Hip_HyperConnectionUpPreMixOp : Hip_DpsOp_AutoReify<
    "hyper_connection_up_pre_mix", [AttrSizedOperandSegments,
                                    OpStateOpInterface]> {
  let summary = "hip.swish -> hip.matmul_nbits -> hip.hyper_connection_pre_mix";
  let description = [{
    The hyper-connection up projection and pre-mix, fused by
    hip-fusion-transform:

      silu_out = swish(x) with `silu_alpha` and `silu_scale` (hip.swish's
                 alpha and input_scale)
      gate     = matmul_nbits(silu_out, B, scales, zero_points, bias)
      output   = hyper_connection_pre_mix(streams, gate) with a feature gate
                 and flattened streams

    with each step rounding as the op it replaces. The attributes are those
    of the three ops. fp16 only.

    `silu_out` and `gate` are the destinations of the two intermediates. Up
    to 4 rows (decode or a speculative verify call) with symmetric int4
    weights run as one kernel and leave them unwritten. Other shapes write
    `silu_out`; without zero points or bias and with a sigmoid gate the rest
    runs as `hip.matmul_nbits_hc_pre_mix`, otherwise the matmul and the
    pre-mix run in turn through `gate`.

    Optional quantized copy of `output` (0 or 2 buffers in `quant_outputs`),
    with the layout and contract of hip.hyper_connection_pre_mix's.

    Example:
    ```mlir
    hip.hyper_connection_up_pre_mix(%ctx)
        ins(%x, %B, %scales, %streams : memref<1x1x320xf16, 1>,
            memref<10240x10x16xui8, 1>, memref<10240x10xf16, 1>,
            memref<1x1x10240xf16, 1>)
        outs(%silu, %gate, %out : memref<1x1x320xf16, 1>,
             memref<1x1x10240xf16, 1>, memref<1x1x2560xf16, 1>)
        {K = 320, N = 10240, bits = 4, block_size = 32, accuracy_level = 4,
         zp_elem_size = 0, silu_scale = 2.0 : f64, branches = 4,
         hidden = 2560, reduction_scale = 2.500000e-01 : f32,
         gate_sigmoid = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$B,
    Hip_TensorOrMemRef:$scales,
    Optional<Hip_TensorOrMemRef>:$zero_points,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$streams,
    Hip_TensorOrMemRef:$silu_out,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$output,
    // Optional quantized output: [] or [a_quant, a_scale]
    Variadic<Hip_TensorOrMemRef>:$quant_outputs,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$bits,
    I64Attr:$block_size,
    I64Attr:$accuracy_level,
    I64Attr:$zp_elem_size,
    DefaultValuedAttr<I64Attr, "2">:$scale_elem_size,
    DefaultValuedAttr<F64Attr, "1.0">:$silu_alpha,
    DefaultValuedAttr<F64Attr, "1.0">:$silu_scale,
    I64Attr:$branches,
    I64Attr:$hidden,
    F32Attr:$reduction_scale,
    DefaultValuedAttr<I64Attr, "0">:$gate_sigmoid,
    DefaultValuedAttr<I64Attr, "0">:$quant_block_size
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `,` $B `,` $scales `,` $streams `:`
        type($x) `,` type($B) `,` type($scales) `,` type($streams) `)`
    (`zero_points` `(` $zero_points^ `:` type($zero_points) `)`)?
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $silu_out `,` $gate `,` $output `:`
        type($silu_out) `,` type($gate) `,` type($output) `)`
    (`quant_outs` `(` $quant_outputs^ `:` type($quant_outputs) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;

  // OpStateOpInterface: the matmul_nbits state of the unfused path.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_matmul_nbits", {});
    }
  }];
}

def Hip_HyperConnectionPostMixOp :
    Hip_DpsOp_AutoReifyInfer<"hyper_connection_post_mix"> {
  let summary = "com.microsoft HyperConnectionPostMix";
  let description = [{
    Writes each stream back and injects one block output. `stream_mix` is
    optional and defaults to the identity. No activation is applied. In FP32:

      base = stream_mix
             ? sum_s stream_mix[row, s, k] * streams[row, s, h]
             : streams[row, k, h]
      Y[row, k, h] = base + post_mix_gate[row, k, h] * block_output[row, h]

    Stream layout and `gate_layout` match `hyper_connection_pre_mix`, except
    a flattened (..., C * H) gate is not a post-mix shape. The sum is
    accumulated in FP32 and rounded to the element type once. f16 and f32.

    Example:
    ```mlir
    hip.hyper_connection_post_mix(%ctx)
        ins(%streams, %block_output, %post_mix :
            memref<1x4x10240xf16, 1>, memref<1x4x2560xf16, 1>,
            memref<1x4x4xf16, 1>)
        outs(%output : memref<1x4x10240xf16, 1>)
        {branches = 4 : i64, flattened = 1 : i64, gate_layout = "branch",
         hidden = 2560 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$streams,
    Hip_TensorOrMemRef:$block_output,
    Hip_TensorOrMemRef:$post_mix,
    Optional<Hip_TensorOrMemRef>:$stream_mix,
    Hip_TensorOrMemRef:$output,
    I64Attr:$branches,
    I64Attr:$hidden,
    I64Attr:$flattened,
    StrAttr:$gate_layout
  );

  // stream_mix is the only optional operand, so its presence follows the
  // operand count. AttrSizedOperandSegments needs two variadic operands.
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $streams `,` $block_output `,` $post_mix (`,` $stream_mix^)?
        `:` type($streams) `,` type($block_output) `,` type($post_mix)
        (`,` type($stream_mix)^)?
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_HyperConnectionPostMixNormOp : Hip_DpsOp_AutoReify<
    "hyper_connection_post_mix_norm", [AttrSizedOperandSegments]> {
  let summary = "HyperConnectionPostMix fused with the following BranchwiseRMSNorm";
  let description = [{
    Post-mix followed by branchwise RMSNorm. `stream_mix` is optional and
    defaults to the identity. `gate_activation` 0 multiplies `gate` as given.
    `gate_activation` 1 treats `gate` as a pre-activation and applies
    round(2 * round(sigmoid(round(gate / 4)))) first. `gate_layout` matches
    `hyper_connection_post_mix`. In FP32, each elementwise result is rounded
    back to the element type before the next one:

      g = gate_activation ? round(2 * round(sigmoid(round(gate / 4)))) : gate
      base = stream_mix
             ? sum_s stream_mix[row, s, k] * streams[row, s, h]
             : streams[row, k, h]
      residual = base + g * block_output
      normed = branchwise_rms(residual) * scale

    `outputs` is [residual, normed], both the streams shape. `norm_scale` is
    1-D of length branches * hidden, one hidden-vector per branch.

    Calls with at most 64 (row, branch) pairs and hidden <= 4096, as at
    decode, reduce the sum of squares in a 1024-thread block; larger calls
    use 256 threads. The reduction order differs, so `normed` for a given
    row may differ by one fp16 ulp (fp32: a few ulps) depending on how many
    rows the call has. `residual` does not depend on it.

    Optional quantized copy of `normed` over its flattened (branches * hidden)
    row (0 or 2 buffers in `quant_outputs`), with the layout and contract of
    hip.skip_rms_norm's quant_outputs. One buffer instead holds the F32
    `normed` as Q8_1 blocks (hip.quantize_q8_1's, rows of branches * hidden
    values).
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$streams,
    Hip_TensorOrMemRef:$block_output,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$norm_scale,
    Optional<Hip_TensorOrMemRef>:$stream_mix,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    // Optional quantized normed: [] or [a_quant, a_scale]
    Variadic<Hip_TensorOrMemRef>:$quant_outputs,
    I64Attr:$branches,
    I64Attr:$hidden,
    I64Attr:$flattened,
    StrAttr:$gate_layout,
    DefaultValuedAttr<I64Attr, "0">:$gate_activation,
    F32Attr:$epsilon,
    DefaultValuedAttr<I64Attr, "0">:$quant_block_size
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $streams `,` $block_output `,` $gate `,` $norm_scale (`,` $stream_mix^)?
        `:` type($streams) `,` type($block_output) `,` type($gate) `,`
        type($norm_scale) (`,` type($stream_mix)^)?
    `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    (`quant_outs` `(` $quant_outputs^ `:` type($quant_outputs) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SkipRmsNormOp :
    Hip_DpsOp_AutoReify<"skip_rms_norm", [AttrSizedOperandSegments]> {
  let summary = "Fused skip + RMS normalization (com.microsoft.SkipSimplifiedLayerNormalization)";
  let description = [{
    Full alignment with Microsoft ONNX Runtime SkipSimplifiedLayerNormalization
    specification (v1).

    Performs fused skip connection addition followed by RMS normalization:
      input_skip_bias_sum = input + skip [+ bias]
      output = RMSNorm(input_skip_bias_sum) * gamma

    RMSNorm(x) = x / sqrt(mean(x^2) + epsilon)

    Inputs (3-4):
      1. input   (required, T) - 3D or 2D input tensor
      2. skip    (required, T) - skip connection tensor (same shape as input)
      3. gamma   (required, T) - 1D normalization weight (hidden_size)
      4. bias    (optional, T) - 1D bias (hidden_size)

    DPS output buffers (1-2, passed as Variadic `outputs`):
      outputs[0] = output             (required, T) - normalized result
      outputs[1] = input_skip_bias_sum (optional, T) - residual sum (input + skip [+ bias])

    Optional quantized copy of `output` (0 or 2 buffers in `quant_outputs`),
    attached by fusion when the normalized row feeds hip.matmul_nbits_group:
      quant_outputs[0] = int8 [..., hidden] in the dp4a deinterleaved layout
      quant_outputs[1] = f32  [..., hidden / quant_block_size] group scales
    quant_block_size must be 32, the only group the producer kernels write.
    The runtime fills them only for the shapes hip_norm_quant_supported()
    accepts; the consumer applies the same test before reading them. The
    buffers are sized for every row regardless, so for other shapes
    (prefill, where the consumer quantizes per projection) they are
    allocated but neither written nor read.

    The adds run in fp32. Without `round_sum` the fp32 sum is normalized, as
    ORT's SkipSimplifiedLayerNormalization does. With `round_sum`, which
    hip-fold-layer-norm sets when it folds a separate hip.add into a
    hip.rms_norm, the result has the bits of those two ops: the sum is first
    rounded to its element type, and the squares add in hip.rms_norm's order.
    `round_sum` excludes quant_outputs.

    Uses destination-passing style: output buffers are provided as arguments.

    Example (without bias, 1 output):
    ```mlir
    hip.skip_rms_norm(%ctx)
        ins(%input, %skip, %gamma : memref<1x128x4096xf16, 1>,
                                     memref<1x128x4096xf16, 1>,
                                     memref<4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {epsilon = 1.0e-05 : f32}
    ```

    Example (with bias, 2 outputs):
    ```mlir
    hip.skip_rms_norm(%ctx)
        ins(%input, %skip, %gamma, %bias :
            memref<1x128x4096xf16, 1>, memref<1x128x4096xf16, 1>,
            memref<4096xf16, 1>, memref<4096xf16, 1>)
        outs(%output, %input_skip_bias_sum : memref<1x128x4096xf16, 1>,
                                              memref<1x128x4096xf16, 1>)
        {epsilon = 1.0e-05 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,

    // MS spec inputs 1-3 (required)
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$skip,
    Hip_TensorOrMemRef:$gamma,

    // MS spec input 4 (optional)
    Optional<Hip_TensorOrMemRef>:$bias,

    // DPS output buffers: [output] or [output, input_skip_bias_sum]
    Variadic<Hip_TensorOrMemRef>:$outputs,
    // Optional quantized output: [] or [a_quant, a_scale]
    Variadic<Hip_TensorOrMemRef>:$quant_outputs,

    // Attributes
    F32Attr:$epsilon,
    DefaultValuedAttr<I64Attr, "0">:$quant_block_size,
    UnitAttr:$round_sum
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $skip `,` $gamma
        ( `,` $bias^ )?
        `:` type($input) `,` type($skip) `,` type($gamma)
        ( `,` type($bias)^ )?
    `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    (`quant_outs` `(` $quant_outputs^ `:` type($quant_outputs) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_SkipLayerNormOp :
    Hip_DpsOp_AutoReify<"skip_layer_norm", [AttrSizedOperandSegments]> {
  let summary = "Fused residual add + layer normalization over the last axis";
  let description = [{
    Residual add fused with LayerNormalization over the last axis, in one
    kernel. com.microsoft.SkipLayerNormalization lowers here directly.
    hip-fold-layer-norm folds a same-shape hip.add in front of
    hip.layer_norm into this op:

      input_skip_bias_sum = input + skip [+ bias]
      output = (sum - mean(sum)) / sqrt(var(sum) + epsilon) * gamma [+ beta]

    The adds run in fp32 in that order. Without `round_sum` the fp32 sum is
    normalized, as ORT's SkipLayerNormalization does. With `round_sum` it is
    first rounded to the element type, as a separate add would round it;
    hip-fold-layer-norm sets it. input_skip_bias_sum is the sum rounded to
    the element type either way.

    Inputs:
      input  (required, T) - [..., hidden]
      skip   (required, T) - same type as input. At runtime it may hold
                             only the trailing rows, e.g. [1, S, hidden]
                             against [B, S, hidden]; each block of input
                             rows then reads all of skip
      gamma  (required, T) - [hidden]
      beta   (optional, T) - [hidden]
      bias   (optional, T) - [hidden], added to the sum before normalizing

    DPS output buffers:
      outputs[0] = output              (required, T)
      outputs[1] = input_skip_bias_sum (optional, T)

    Example:
    ```mlir
    hip.skip_layer_norm(%ctx)
        ins(%input, %skip, %gamma : memref<1x128x768xf16, 1>,
            memref<1x128x768xf16, 1>, memref<768xf16, 1>,
            beta %beta : memref<768xf16, 1>)
        outs(%output, %sum : memref<1x128x768xf16, 1>,
                             memref<1x128x768xf16, 1>)
        {epsilon = 1.0e-05 : f32}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$skip,
    Hip_TensorOrMemRef:$gamma,
    Optional<Hip_TensorOrMemRef>:$beta,
    Optional<Hip_TensorOrMemRef>:$bias,

    // DPS output buffers: [output] or [output, input_skip_bias_sum]
    Variadic<Hip_TensorOrMemRef>:$outputs,

    F32Attr:$epsilon,
    UnitAttr:$round_sum
  ), Hip_QdqIoAttrs, Hip_QdqSecondInputAttrs);

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $skip `,` $gamma
        `:` type($input) `,` type($skip) `,` type($gamma)
        ( `,` `beta` $beta^ `:` type($beta) )?
        ( `,` `bias` $bias^ `:` type($bias) )?
    `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_RopeOp : Hip_DpsOp_WithInfer<"rope"> {
  let summary = "Rotary position embedding (RoPE)";
  let description = [{
    Applies rotary position embedding to the input tensor.

    Uses destination-passing style: output buffer is provided as argument.

    `position_ids` is OPTIONAL, mirroring the two forms of the ONNX
    RotaryEmbedding operator:
    - Present (com.microsoft.RotaryEmbedding / native with position_ids):
      cos_cache/sin_cache are a 2D lookup table `[max_position, rotary_dim/2]`
      indexed by `position_ids[b, s]`.
    - Absent (native ai.onnx RotaryEmbedding opset>=23 without position_ids):
      cos_cache/sin_cache are already position-expanded to
      `[batch, seq, rotary_dim/2]`, so the runtime indexes them directly by
      the flattened token position `b*seq + s`. (HF exports precompute the
      per-token cos/sin via a Gather, leaving the RotaryEmbedding node with
      no position_ids operand.)

    Attributes:
    - interleaved: Rotary embedding interleaved format (0 or 1)
    - num_heads: Number of attention heads
    - rotary_embedding_dim: Dimension of rotary embedding

    Example:
    ```mlir
    hip.rope(%ctx)
        ins(%input, %cos_cache, %sin_cache :
            memref<1x128x4096xf16, 1>,
            memref<131072x64xf16, 1>, memref<131072x64xf16, 1>)
        position_ids(%position_ids : memref<1x128xi64, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {interleaved = 0 : i64, num_heads = 32 : i64, rotary_embedding_dim = 128 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Optional<Hip_TensorOrMemRef>:$position_ids,
    Hip_TensorOrMemRef:$cos_cache,
    Hip_TensorOrMemRef:$sin_cache,
    Hip_TensorOrMemRef:$output,
    I64Attr:$interleaved,
    I64Attr:$num_heads,
    I64Attr:$rotary_embedding_dim
  );

  // position_ids is the only optional operand; MLIR resolves its presence from
  // the operand count (no AttrSizedOperandSegments needed). It has a keyword
  // clause of its own: as a `,`-led group between $input and $cos_cache, an
  // op without it printed three operands that the parser, committing to the
  // group at the first `,`, read as input, position_ids and cos_cache.
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $cos_cache `,` $sin_cache `:`
        type($input) `,` type($cos_cache) `,` type($sin_cache)
    `)`
    (`position_ids` `(` $position_ids^ `:` type($position_ids) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasCanonicalizer = 1;
}

def Hip_MRotaryEmbeddingOp : Hip_DpsOp_AutoReifyInfer<"mrotary_embedding"> {
  let summary = "Multimodal rotary position embedding (M-RoPE)";
  let description = [{
    com.microsoft MRotaryEmbedding restricted to rank-3 input and
    interleaved = 0.

    Shapes, with T = f16 or f32:
      input, output        [B, S, num_heads * head_size]          T
      position_ids         [3, B, S]                              i64
      cos_cache, sin_cache [max_position, rotary_embedding_dim/2] T

    The three position_ids streams are T, H and W. `mrope_section` = [t, h, w]
    with t + h + w = rotary_embedding_dim / 2 assigns each cache column c a
    stream k(c):
      mrope_layout = 0: c < t -> T, c < t + h -> H, otherwise W.
      mrope_layout = 1: H if c % 3 == 1 and c < 3h, W if c % 3 == 2 and
                        c < 3w, otherwise T.
    For every token and head, with half = rotary_embedding_dim / 2,
    p = position_ids[k(c), b, s], cs = T(cos_cache[p, c] * scale) and
    sn = T(sin_cache[p, c] * scale):
      out[c]        = x[c] * cs - x[c + half] * sn
      out[c + half] = x[c + half] * cs + x[c] * sn
    Channels [rotary_embedding_dim, head_size) are copied. A column whose p is
    outside [0, max_position) is copied unrotated.

    Example:
    ```mlir
    hip.mrotary_embedding(%ctx)
        ins(%input, %position_ids, %cos_cache, %sin_cache :
            memref<1x7x6144xf16, 1>, memref<3x1x7xi64, 1>,
            memref<262144x32xf16, 1>, memref<262144x32xf16, 1>)
        outs(%output : memref<1x7x6144xf16, 1>)
        {mrope_layout = 1 : i64, mrope_section = [11, 11, 10],
         num_heads = 24 : i64, rotary_embedding_dim = 64 : i64,
         scale = 1.0 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$position_ids,
    Hip_TensorOrMemRef:$cos_cache,
    Hip_TensorOrMemRef:$sin_cache,
    Hip_TensorOrMemRef:$output,
    I64Attr:$num_heads,
    I64Attr:$rotary_embedding_dim,
    I64ArrayAttr:$mrope_section,
    DefaultValuedAttr<I64Attr, "0">:$mrope_layout,
    DefaultValuedAttr<F32Attr, "1.0">:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $position_ids `,` $cos_cache `,` $sin_cache `:`
        type($input) `,` type($position_ids) `,` type($cos_cache) `,`
        type($sin_cache)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_MiopenAddOp : Hip_DpsOp_Broadcast<"miopen.add",
                                          /*operandGetters=*/["A", "B"],
                                          /*outsAccessor=*/"C"> {
  let summary = "Element-wise add via miopenOpTensor(miopenTensorOpAdd)";
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$A,
    Hip_TensorOrMemRef:$B,
    Hip_TensorOrMemRef:$C
  );
  // result_tensors inherited from Hip_DpsOp
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Hip_MulOp : Hip_DpsOp_Broadcast<"mul", /*operandGetters=*/["Lhs", "Rhs"],
                                    /*outsAccessor=*/"Output",
                                    /*traits=*/[OpStateOpInterface]> {
  let summary = "Elementwise multiplication";

  // OpStateOpInterface: hip.mul/add/min/max all lower to wrap_elementwise.
  // The op-state slot itself is unused (OpTensorState is an empty struct);
  // it exists only because every OpStateOpInterface op must construct one.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_optensor",
          {});
    }
  }];
  let description = [{
    Performs elementwise multiplication: output = lhs * rhs

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.mul(%ctx) ins(%lhs, %rhs : memref<1x128x14336xf16, 1>,
                                   memref<1x128x14336xf16, 1>)
                  outs(%output : memref<1x128x14336xf16, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  // result_tensors inherited from Hip_DpsOp
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  // Recognizes ReduceSum(x) * (1 / N) as hip.reduce_mean. See
  // lib/Dialect/Hip/IR/HipMulCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_AddOp : Hip_DpsOp_Broadcast<"add", /*operandGetters=*/["Lhs", "Rhs"],
                                    /*outsAccessor=*/"Output",
                                    /*traits=*/[OpStateOpInterface]> {
  let summary = "Elementwise addition";

  // OpStateOpInterface: shared OpTensorState (see hip.mul).
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_optensor",
          {});
    }
  }];
  let description = [{
    Performs elementwise addition: output = lhs + rhs

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.add(%ctx) ins(%lhs, %rhs : memref<1x128x32xf16, 1>,
                                   memref<1x128x32xf16, 1>)
                  outs(%output : memref<1x128x32xf16, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  // result_tensors inherited from Hip_DpsOp
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def Hip_MinOp : Hip_DpsOp_Broadcast<"min", /*operandGetters=*/["Lhs", "Rhs"],
                                    /*outsAccessor=*/"Output",
                                    /*traits=*/[OpStateOpInterface]> {
  let summary = "Elementwise minimum";

  // OpStateOpInterface: shared OpTensorState (see hip.mul).
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_optensor",
          {});
    }
  }];
  let description = [{
    Performs elementwise minimum: output = min(lhs, rhs)

    Supports multidirectional (NumPy-style) broadcasting via the runtime's
    wrap_elementwise dispatch.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.min(%ctx) ins(%lhs, %rhs : memref<3xf32, 1>,
                                   memref<3xf32, 1>)
                  outs(%output : memref<3xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_MaxOp : Hip_DpsOp_Broadcast<"max",
                                    /*operandGetters=*/["Lhs", "Rhs"],
                                    /*outsAccessor=*/"Output",
                                    /*traits=*/[OpStateOpInterface]> {
  let summary = "Elementwise maximum";

  // OpStateOpInterface: shared OpTensorState (see hip.mul).
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_optensor",
          {});
    }
  }];
  let description = [{
    Performs elementwise maximum: output = max(lhs, rhs)

    Supports multidirectional (NumPy-style) broadcasting via the runtime's
    wrap_elementwise dispatch.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.max(%ctx) ins(%lhs, %rhs : memref<3xf32, 1>,
                                   memref<3xf32, 1>)
                  outs(%output : memref<3xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_MiopenSoftmaxOp : Hip_DpsOp_AutoReifyInfer<"miopen.softmax"> {
  let summary = "Softmax over one axis of the input (last axis by default)";
  let description = [{
    Normalizes `input` over `axis`. `axis` is a non-negative dimension index,
    or -1 for the last dimension. The default is -1.

    With the input viewed as [outer, axis_len, inner], the last axis is the
    contiguous row case (`inner == 1`). Any other axis lowers to the strided
    runtime entry point, which reads `inner` elements apart.

    `log_output` makes it a log softmax, x - max - log(sum(exp(x - max))),
    computed by the same row kernels without forming the probabilities (last
    axis only). With the `qdq_*` attributes (see Hip_QdqIoAttrs) `input` and
    `output` hold quantized codes of one 8- or 16-bit type and the kernel
    dequantizes and quantizes them itself (last axis only; there is no log
    softmax with quantized I/O).

    Example:
    ```mlir
    hip.miopen.softmax(%ctx) ins(%x : memref<1x30x512x512xf32, 1>)
                             outs(%y : memref<1x30x512x512xf32, 1>)
                             {axis = 1 : i64}
    ```
  }];
  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$log_output
  ), Hip_QdqIoAttrs);
  // result_tensors inherited from Hip_DpsOp
  // The float form, without the qdq_* attributes.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$input,
                   "::mlir::Value":$output,
                   CArg<"bool", "false">:$log_output,
                   CArg<"int64_t", "-1">:$axis), [{
      build($_builder, $_state, ctx, input, output,
            $_builder.getI64IntegerAttr(axis),
            $_builder.getBoolAttr(log_output), ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>
  ];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

// ===== Custom HIP kernel ops (no library equivalent) =========================

def Hip_TransposeOp : Hip_DpsOp_WithInfer<"transpose", "Output",
    [DeclareOpInterfaceMethods<ElementMoveOpInterface>]> {
  let summary = "N-D transpose with arbitrary permutation (ONNX Transpose)";
  let description = [{
    Permutes the dimensions of the input tensor according to the `perm`
    attribute. Output dim i corresponds to input dim perm[i]. Implements
    the ONNX Transpose operator.

    The `perm` attribute is a list of integers and must be a permutation of
    [0, 1, ..., rank-1]. Its length must equal the rank of the input. When
    the ONNX `perm` attribute is omitted, the converter materializes the
    default reverse permutation `[rank-1, ..., 0]` here.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.transpose(%ctx) ins(%input : memref<1x2x3xf32, 1>)
                        outs(%output : memref<2x3x1xf32, 1>)
                        {perm = [1, 2, 0]}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$perm
  );
  // result_tensors inherited from Hip_DpsOp
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def Hip_ReverseOp : Hip_DpsOp_AutoReifyInfer<"reverse"> {
  let summary = "Reverse the element order along the given axes";
  let description = [{
    Copies `input` to `output` with the element order reversed along every
    axis in `axes`: output[..., i, ...] = input[..., n - 1 - i, ...].
    `input` and `output` have the same shape and element type.

    A constant negative-step ONNX Slice becomes a positive-step
    `tensor.extract_slice` over the same elements followed by this op, so the
    slice needs neither its parameters on the device nor a host
    synchronization.

    The input may keep a strided layout after bufferization (for example a
    `memref.subview` of the sliced tensor): the lowering reads the view through
    its descriptor, so no identity-layout copy is made first. The lowering is
    one `wrap_strided_copy_nd` call with negated source strides on the
    reversed axes.

    Example:
    ```mlir
    hip.reverse(%ctx) ins(%x : memref<2x49xf32, strided<[51, 1], offset: 1>, 1>)
                      outs(%y : memref<2x49xf32, 1>) {axes = [1]}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$axes
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_ConcatOp : Hip_DpsOp_AutoReifyInfer<"concat"> {
  let summary = "Concatenate tensors along an axis in one kernel launch";
  let description = [{
    Writes `inputs` side by side along `axis` into `output`. Every input has
    the output's rank and element type and matches it on every other axis.

    Each input and the output are viewed as [outer, width], where `outer` is
    the product of the dims before `axis`; one kernel reads every input and
    writes the joined rows. ONNX Concat uses this op when `outer` is greater
    than one, where copying each input on its own would need one strided copy
    per input; other concats keep the `tensor.insert_slice` form.

    Example:
    ```mlir
    hip.concat(%ctx) ins(%a, %b : memref<4x3xf32, 1>, memref<4x5xf32, 1>)
                     outs(%r : memref<4x8xf32, 1>) {axis = 1 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Variadic<Hip_TensorOrMemRef>:$inputs,
    Hip_TensorOrMemRef:$output,
    I64Attr:$axis
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $inputs `:` type($inputs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_GatherOp : Hip_DpsOp_WithInfer<"gather"> {
  let summary = "Gather elements along an axis";
  let description = [{
    Gathers elements from data tensor along the given axis using indices.
    Implements the ONNX Gather operator.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.gather(%ctx) ins(%data, %indices : memref<3x4xf32, 1>, memref<2xi64, 1>)
                     outs(%output : memref<2x4xf32, 1>) {axis = 0 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$axis
  );
  // result_tensors inherited from Hip_DpsOp
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `:` type($data) `,` type($indices) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Gathers the rows of a hip.layer_norm before normalizing them. See
  // lib/Dialect/Hip/IR/HipGatherCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_OneHotOp : Hip_DpsOp_WithInfer<"one_hot"> {
  let summary = "Expand indices into a one-hot tensor along an axis";
  let description = [{
    Implements ONNX OneHot: inserts a `depth`-sized axis into the output
    and writes `on_value` at index positions from `indices`, filling all
    other slots with `off_value` from the 2-element `values` tensor.

    Example:
    ```mlir
    hip.one_hot(%ctx)
        ins(%indices, %depth, %values :
            memref<2x2xi64, 1>, memref<i64, 1>, memref<2xf32, 1>)
        outs(%output : memref<2x2x10xf32, 1>) {axis = -1 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$depth,
    Hip_TensorOrMemRef:$values,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "-1">:$axis
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $indices `,` $depth `,` $values `:` type($indices) `,` type($depth) `,` type($values) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_CompressOp : Hip_DpsOp_WithInfer<"compress"> {
  let summary = "Select slices or elements where a 1-D condition is true";
  let description = [{
    Implements ONNX Compress: along `axis`, keep only slices whose
    corresponding `condition` entry is true, in condition order. When
    `flatten` is true the input is treated as a 1-D tensor before selection
    (no `axis` attribute on the ONNX op).

    The selected extent is data-dependent (the number of true entries), and
    the `outs` destination defines it: the kernel writes exactly that many
    slices, densely, starting at the destination's first slice. The condition
    LENGTH is only an upper bound, so the ONNX->HIP converter sizes a dynamic
    destination extent from the real count -- scanned on device and read back
    with `hip.readback_dim` before the destination is allocated -- rather than
    from the condition length. Reification therefore reports the destination's
    extent, which is also what sizes `hip.alloc_output` for a graph output.

    Example:
    ```mlir
    hip.compress(%ctx)
        ins(%input, %condition : memref<3x2xf32, 1>, memref<3xi1, 1>)
        outs(%output : memref<2x2xf32, 1>) {axis = 0 : i64, flatten = false}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$condition,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$flatten
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $condition `:` type($input) `,` type($condition) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ScatterElementsOp : Hip_DpsOp_AutoReifyInfer<"scatter_elements"> {
  let summary = "Scatter updates along an axis using same-rank indices";
  let description = [{
    Implements ONNX ScatterElements: produce an `output` tensor with the
    same shape as `data` by copying `data`, then writing `updates` at
    positions specified by `indices` along `axis`. Supports the same
    `reduction` modes as ScatterND (`none`, `add`, `mul`, `min`, `max`).

    Example:
    ```mlir
    hip.scatter_elements(%ctx)
        ins(%data, %indices, %updates :
            memref<2x2xf32, 1>, memref<2x2xi32, 1>, memref<2x2xf32, 1>)
        outs(%output : memref<2x2xf32, 1>) {axis = 1 : i64, reduction = "none"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$updates,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$axis,
    DefaultValuedAttr<StrAttr, "\"none\"">:$reduction
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `,` $updates `:` type($data) `,` type($indices) `,` type($updates) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_GatherElementsOp : Hip_DpsOp_WithInfer<"gather_elements"> {
  let summary = "Gather elements along an axis using same-rank indices";
  let description = [{
    Gathers values from the data tensor at positions specified by the
    indices tensor along the given axis. Output shape matches indices shape.
    Implements the ONNX GatherElements operator.

    Example:
    ```mlir
    hip.gather_elements(%ctx)
        ins(%data, %indices : memref<2x2xf32, 1>, memref<2x2xi32, 1>)
        outs(%output : memref<2x2xf32, 1>) {axis = 1 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$axis
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `:` type($data) `,` type($indices) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Turns a GatherElements with one index vector broadcast over the other
  // axes into a hip.gather. See lib/Dialect/Hip/IR/HipGatherElementsCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_TopKOp : Hip_DpsOp<"top_k"> {
  let summary = "Retrieve top-K values and indices along an axis";
  let description = [{
    Implements the ONNX TopK operator: along `axis`, select the top `K`
    elements from the input and return their values and indices.

    Inputs:
      x - data tensor
      k - scalar or 1-element int64 tensor giving K

    DPS outputs (always 2):
      values - same element type as x
      indices - int64

    `k_value` is K when the producer knows it at compile time, that is when
    `k` is a constant. The runtime then launches with it directly. Without it
    the runtime reads `k` back from the device, which synchronizes the stream.
    It must equal the value held by `k`.

    Example:
    ```mlir
    hip.top_k(%ctx)
        ins(%x, %k : memref<3x4xf32, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<3x2xf32, 1>, memref<3x2xi64, 1>)
        {axis = 1 : i64, k_value = 2 : i64, largest = true, sorted = true}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$k,
    Hip_TensorOrMemRef:$values,
    Hip_TensorOrMemRef:$indices,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<BoolAttr, "true">:$largest,
    DefaultValuedAttr<BoolAttr, "true">:$sorted,
    OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$k_value
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `,` $k `:` type($x) `,` type($k) `)`
    `outs` `(` $values `,` $indices `:` type($values) `,` type($indices) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_RandomNormalLikeOp : Hip_DpsOp_AutoReifyInfer<"random_normal_like"> {
  let summary = "Fill a tensor with normal random values, copying the input shape";
  let description = [{
    Implements ONNX RandomNormalLike. The input is a shape donor: its values
    are not read. The output has the same rank and dimensions, including
    dynamic dimensions, and is filled with Normal(mean, scale) samples.

    Output element types are f16, bf16, f32, and f64, at rank 0 through 8.
    `mean` and `scale` are f32 attributes (defaults 0 and 1). `seed`, when
    set, makes the fill reproducible inside hip-ep. ONNX does not define the
    generator, so the values are not bit-identical to another runtime. An
    absent seed is chosen from the clock at each run.

    The generator is one Box-Muller sample per element from a counter hash of
    (seed, index), so the element count can change with the input shape
    without recompiling.

    Example:
    ```mlir
    hip.random_normal_like(%ctx)
        ins(%input : tensor<?x?x?xf16>)
        outs(%output : tensor<?x?x?xf16>)
        {mean = 0.0 : f32, scale = 1.0 : f32, seed = 1.0 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F32Attr, "0.0">:$mean,
    DefaultValuedAttr<F32Attr, "1.0">:$scale,
    OptionalAttr<F32Attr>:$seed
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ArgMaxOp : Hip_DpsOp_AutoReifyInfer<"arg_max"> {
  let summary = "Index of the maximum element along an axis";
  let description = [{
    Implements ONNX ArgMax: along `axis`, write the index of the maximum
    element into `output`. `keepdims = 0` drops the reduced axis;
    `keepdims = 1` leaves it as size 1. `select_last_index = 0` keeps the
    first occurrence; `select_last_index = 1` keeps the last.

    Output element type is integer (i64 for the ONNX importer). The input
    element type is preserved on `data` and compared as that type, including
    integers. NaN outranks every number: the first NaN wins unless
    `select_last_index` is set, in which case the last NaN wins. Supported
    inputs are f16, bf16, f32, f64, i8, ui8, i16, ui16, i32, and i64, at rank
    1 through 8. ui32 and ui64 are rejected. A zero-length reduction axis is
    rejected by the runtime.

    Example:
    ```mlir
    hip.arg_max(%ctx)
        ins(%data : tensor<?x?xi32>)
        outs(%indices : tensor<?xi64>)
        {axis = 1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$axis,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$select_last_index
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `:` type($data) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_RangeOp : Hip_DpsOp_WithInfer<"range"> {
  let summary = "Generate 1-D range tensor";
  let description = [{
    Implements ONNX Range semantics:
      output[i] = start + i * delta, limit is exclusive.

    start/limit/delta are scalar tensors (rank-0), output is rank-1.
    Uses destination-passing style: output buffer is provided as argument.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$start,
    Hip_TensorOrMemRef:$limit,
    Hip_TensorOrMemRef:$delta,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $start `,` $limit `,` $delta `:`
    type($start) `,` type($limit) `,` type($delta) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SiluOp : Hip_DpsOp_AutoReifyInfer<"silu"> {
  let summary = "SiLU activation: output = input * sigmoid(input)";
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output
  );
  // result_tensors inherited from Hip_DpsOp
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Hip_SigmoidOp : Hip_DpsOp_AutoReifyInfer<"sigmoid", "Y"> {
  let summary = "Sigmoid activation";
  let description = [{
    Applies sigmoid activation: y = 1 / (1 + exp(-x))

    Lowered via the unified unary elementwise path (wrap_sigmoid).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.sigmoid(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                      outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_TanhOp : Hip_DpsOp_AutoReifyInfer<"tanh", "Y"> {
  let summary = "Tanh activation";
  let description = [{
    Applies hyperbolic-tangent activation: y = tanh(x)

    Lowered via the unified unary elementwise path (wrap_tanh).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.tanh(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                   outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SoftplusOp : Hip_DpsOp_AutoReifyInfer<"softplus", "Y"> {
  let summary = "Softplus activation: y = ln(exp(x) + 1)";

  let description = [{
    Applies the softplus activation function element-wise.
    Implements the standard ONNX Softplus operator.

    Formula: Y = ln(exp(X) + 1)

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.softplus(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                       outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_GeluOp : Hip_DpsOp_AutoReifyInfer<"gelu"> {
  let summary = "GELU activation (Gaussian Error Linear Unit)";
  let description = [{
    Applies the GELU activation function element-wise.
    Implements the ONNX Gelu operator with support for both exact and approximate modes.

    Approximate mode (approximate="tanh"):
      Y ≈ 0.5 * X * (1 + tanh(sqrt(2/π) * (X + 0.044715 * X³)))

    Exact mode (approximate="none", default):
      Y = X * 0.5 * (1.0 + erf(X / sqrt(2.0)))

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.gelu(%ctx) ins(%x : memref<1x128x768xf16, 1>)
                   outs(%y : memref<1x128x768xf16, 1>)
                   {approximate = "tanh"}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<StrAttr, "\"none\"">:$approximate
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_BiasGeluOp : Hip_DpsOp_AutoReifyInfer<"bias_gelu"> {
  let summary = "Fused bias-add + GELU (erf) activation";
  let description = [{
    Computes Gelu(data + bias) where bias is a 1D tensor broadcast along the
    last dimension of data. Implements com.microsoft.BiasGelu with the exact
    (erf-based) Gelu formula.

    Example:
    ```mlir
    hip.bias_gelu(%ctx) ins(%data, %bias : tensor<1x128x768xf16>, tensor<768xf16>)
                        outs(%out : tensor<1x128x768xf16>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$bias,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $bias `:` type($data) `,` type($bias) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_FastGeluOp : Hip_DpsOp_AutoReifyInfer<"fast_gelu"> {
  let summary = "Fast GELU (tanh approx) with optional 1D bias broadcast";
  let description = [{
    Computes FastGelu(x [+ broadcast(bias)]) using the tanh approximation.
    Implements com.microsoft.FastGelu. When bias is omitted, applies FastGelu
    to the input directly.

    Example:
    ```mlir
    hip.fast_gelu(%ctx) ins(%x : tensor<1x128x768xf16>)
                        outs(%y : tensor<1x128x768xf16>)
    hip.fast_gelu(%ctx) ins(%x : tensor<1x128x768xf16>)
                        bias(%b : tensor<768xf16>)
                        outs(%y : tensor<1x128x768xf16>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_PReluOp : Hip_DpsOp_Broadcast<"prelu",
                                    /*operandGetters=*/["X", "Slope"]> {
  let summary = "PRelu activation: y = x >= 0 ? x : slope * x";
  let description = [{
    Applies PRelu element-wise. slope is unidirectional-broadcastable onto x,
    including a scalar and a per-channel 1xCx1x1 slope.

    Formula: Y = X if X >= 0, else slope * X

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.prelu(%ctx) ins(%x, %slope : memref<1x64x8x8xf32, 1>,
                                    memref<1x64x1x1xf32, 1>)
                    outs(%y : memref<1x64x8x8xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$slope,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `,` $slope `:` type($x) `,` type($slope) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Turns a PRelu whose constant slope is one value into a LeakyRelu. See
  // lib/Dialect/Hip/IR/HipPReluCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_LeakyReluOp : Hip_DpsOp_AutoReify<"leaky_relu"> {
  let summary = "LeakyRelu activation: y = x >= 0 ? x : alpha * x";
  let description = [{
    Applies LeakyRelu activation element-wise.
    Implements the ONNX LeakyRelu operator.

    Formula: Y = X if X >= 0, else alpha * X

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.leaky_relu(%ctx) ins(%x : memref<3x4xf32, 1>)
                         outs(%y : memref<3x4xf32, 1>)
                         {alpha = 0.01 : f64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F64Attr, "0.01">:$alpha
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_LRNOp : Hip_DpsOp_AutoReify<"lrn"> {
  let summary = "Local response normalization across channels";
  let description = [{
    ONNX LRN. For X[n, c, d1, ..., dk] the window is the channels

      max(0, c - floor((size - 1) / 2)) through
      min(C - 1, c + ceil((size - 1) / 2))

    inclusive. square_sum is the sum of squares in that window, and

      Y = X / (bias + alpha / size * square_sum) ^ beta

    Rank is at least 2. Axis 0 is the batch and axis 1 is the channel.
    The element type is f16, bf16, f32, or f64.

    Example:
    ```mlir
    hip.lrn(%ctx) ins(%x : memref<1x64x56x56xf32, 1>)
                  outs(%y : memref<1x64x56x56xf32, 1>)
                  {size = 5 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F64Attr, "0.0001">:$alpha,
    DefaultValuedAttr<F64Attr, "0.75">:$beta,
    DefaultValuedAttr<F64Attr, "1.0">:$bias,
    I64Attr:$size
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_TriluOp : Hip_DpsOp_AutoReify<"trilu"> {
  let summary = "Keep the upper or lower triangle of the last two dimensions";
  let description = [{
    ONNX Trilu. For an input of shape [*, N, M], element (row, col) of each
    matrix is kept when upper != 0 and col - row >= k, or when upper == 0 and
    col - row <= k. Every other element is zero. k defaults to 0 and upper
    defaults to 1 (upper triangle, matching ONNX).

    Example:
    ```mlir
    hip.trilu(%ctx) ins(%x : memref<1x4x4xf32, 1>)
                    outs(%y : memref<1x4x4xf32, 1>)
                    {k = 0 : i64, upper = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<SI64Attr, "0">:$k,
    DefaultValuedAttr<SI64Attr, "1">:$upper
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SwishOp : Hip_DpsOp_AutoReify<"swish"> {
  let summary = "Swish activation: y = x * sigmoid(alpha * x)";
  let description = [{
    Applies the ONNX Swish activation element-wise. com.microsoft QuickGelu
    is the same formula; its alpha defaults to 1.702 rather than 1.

    `input_scale` first replaces x with z = input_scale * x, rounded to the
    element type, then computes z * sigmoid(alpha * z). That is
    com.microsoft ScaledSiLU with alpha = 1; the default of 1 leaves x as is.

    Uses destination-passing style: the output buffer is provided as an
    argument. The fused runtime kernel supports f16, f32, bf16, and f64.

    Example:
    ```mlir
    hip.swish(%ctx) ins(%x : memref<3x4xf32, 1>)
                    outs(%y : memref<3x4xf32, 1>)
                    {alpha = 0.5 : f64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<F64Attr, "1.0">:$alpha,
    DefaultValuedAttr<F64Attr, "1.0">:$input_scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SwigluOp : Hip_DpsOp_AutoReify<"swiglu"> {
  let summary = "Fused SwiGLU activation";
  let description = [{
    Applies the gated activation element-wise:

      output = (gate * sigmoid(gate)) * up

    The operands and output must have identical shapes; this operation does
    not perform broadcasting. The fused runtime kernel supports f16, f32,
    bf16, and f64. With promote_activation, f16 inputs and output use f32
    sigmoid and multiply intermediates; only the final result rounds to f16.
    With `round_before_cast` the last product rounds to f32 before that, as an
    f32 multiply followed by a hip.cast rounds it. Fusion sets it on an f32 op
    and carries it over when the op absorbs its casts; it changes only the
    promoted form.

    `activation_alpha`, `activation_beta` and `swiglu_limit` select the
    clamped form `hip.qmoe` applies between its projections (GPT-OSS's
    SwiGLU), element-wise:

      g = min(gate, swiglu_limit)
      u = clamp(up, -swiglu_limit, swiglu_limit)
      output = g / (1 + exp(-activation_alpha * g)) * (u + activation_beta)

    `swiglu_limit` 0 (the default) clamps nothing. With the defaults (alpha
    1, beta 0, limit 0) the op is the plain SwiGLU above. The clamped form
    computes in f32 and rounds once, for f16, bf16 and f32; it does not
    combine with promote_activation.

    Example:
    ```mlir
    hip.swiglu(%ctx) ins(%gate, %up : memref<3x4xf16, 1>,
                                      memref<3x4xf16, 1>)
                       outs(%output : memref<3x4xf16, 1>)
    hip.swiglu(%ctx) ins(%gate, %up : memref<3x4xf32, 1>,
                                      memref<3x4xf32, 1>)
                       outs(%output : memref<3x4xf32, 1>)
                       {activation_alpha = 1.702 : f32,
                        activation_beta = 1.0 : f32, swiglu_limit = 7.0 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$up,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<BoolAttr, "false">:$promote_activation,
    DefaultValuedAttr<F32Attr, "1.0f">:$activation_alpha,
    DefaultValuedAttr<F32Attr, "0.0f">:$activation_beta,
    DefaultValuedAttr<F32Attr, "0.0f">:$swiglu_limit,
    DefaultValuedAttr<BoolAttr, "false">:$round_before_cast
  );

  // Plain SwiGLU, the clamped form's attributes at their defaults.
  let builders = [
    OpBuilder<(ins "::mlir::TypeRange":$result_tensors, "::mlir::Value":$ctx,
                   "::mlir::Value":$gate, "::mlir::Value":$up,
                   "::mlir::Value":$output,
                   CArg<"bool", "false">:$promote_activation,
                   CArg<"bool", "false">:$round_before_cast), [{
      build($_builder, $_state, result_tensors, ctx, gate, up, output,
            promote_activation, ::llvm::APFloat(1.0f), ::llvm::APFloat(0.0f),
            ::llvm::APFloat(0.0f), round_before_cast);
    }]>
  ];

  let extraClassDeclaration = [{
    /// True when the clamped form's attributes differ from plain SwiGLU's.
    bool isClamped() {
      return getActivationAlpha().convertToFloat() != 1.0f ||
             getActivationBeta().convertToFloat() != 0.0f ||
             getSwigluLimit().convertToFloat() != 0.0f;
    }
  }];

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $gate `,` $up `:` type($gate) `,` type($up) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ScaledMaskedSoftmaxOp : Hip_DpsOp_AutoReify<"scaled_masked_softmax"> {
  let summary = "Softmax over the last axis of scaled, id-masked scores";
  let description = [{
    With the scores viewed as [outer, R, C] (R and C the last two axes):

      output[o, r, c] = softmax_c(row_ids[r] == col_ids[c]
                                      ? round(input[o, r, c] * scale)
                                      : fill)

    where round() is to the element type, as a separate multiply would store
    it. An id vector of length 1 broadcasts across its axis; any other length
    must equal the axis it indexes, which the runtime checks.

    Produced by hip-fusion-transform from mul(scores, scale) ->
    where(equal(row_ids[R,1], col_ids[1,C]), ., fill) -> miopen.softmax, the
    per-frame attention mask of Qwen-VL style vision encoders. It never
    materializes the mask or either intermediate score tensor.

    Example:
    ```mlir
    hip.scaled_masked_softmax(%ctx) ins(%scores, %ids, %ids :
        memref<16x?x?xf16>, memref<?xi64>, memref<?xi64>)
        outs(%out : memref<16x?x?xf16>) {fill = -6.5504e+04 : f32,
        scale = 0.1178 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$row_ids,
    Hip_TensorOrMemRef:$col_ids,
    Hip_TensorOrMemRef:$output,
    F32Attr:$scale,
    F32Attr:$fill
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $row_ids `,` $col_ids `:` type($input)
    `,` type($row_ids) `,` type($col_ids) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_GegluOp : Hip_DpsOp_AutoReifyInfer<"geglu"> {
  let summary = "GELU-gated linear unit over the two halves of the last axis";
  let description = [{
    Splits the last axis of `input` (extent 2F) into a value half and a gate
    half and multiplies the value by the exact (erf) GELU of the gate:

      output[..., j] = input[..., j] * gelu(input[..., F + j]),   j < F

    The leading extents of input and output are equal and the output's last
    extent is F. Supports f16 and f32; the arithmetic is f32.

    Example:
    ```mlir
    hip.geglu(%ctx) ins(%input : memref<2x4096x2560xf16, 1>)
                    outs(%output : memref<2x4096x1280xf16, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_ReciprocalOp : Hip_DpsOp_AutoReifyInfer<"reciprocal", "Y"> {
  let summary = "Element-wise reciprocal: y = 1/x";
  let description = [{
    Computes the reciprocal of each element.
    Implements the standard ONNX Reciprocal operator.

    Formula: Y = 1 / X

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.reciprocal(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                         outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SqrtOp : Hip_DpsOp_AutoReifyInfer<"sqrt", "Y"> {
  let summary = "Element-wise square root: y = sqrt(x)";
  let description = [{
    Computes the square root of each element.
    Formula: Y = sqrt(X) = X^0.5

    Negative inputs return NaN (per ONNX Sqrt specification).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.sqrt(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                   outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Recognizes Sqrt(ReduceSum(x * x)) as hip.reduce_l2. See
  // lib/Dialect/Hip/IR/HipSqrtCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_PowOp : Hip_DpsOp_AutoReify<"pow"> {
  let summary = "Element-wise power with a compile-time scalar exponent";
  let description = [{
    Computes Y = X ^ exponent element-wise. The exponent is a compile-time
    scalar baked into the op. Integer exponents that decompose to Mul, and
    the exponents 0.5, -0.5, and -1, are rewritten before this op is created.

    A negative base with a non-integer exponent yields NaN.

    Uses destination-passing style: the output buffer is provided as an
    argument. The runtime kernel supports f16, f32, bf16, and f64.

    Example:
    ```mlir
    hip.pow(%ctx) ins(%x : memref<4x8xf32, 1>)
                  outs(%y : memref<4x8xf32, 1>)
                  {exponent = 2.2 : f64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    F64Attr:$exponent
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_DivOp : Hip_DpsOp_Broadcast<"div", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Elementwise division";
  let description = [{
    Performs elementwise division: output = lhs / rhs

    Supports multidirectional (Numpy-style) broadcasting.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.div(%ctx) ins(%lhs, %rhs : memref<3x4xf32, 1>,
                                   memref<3x4xf32, 1>)
                  outs(%output : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_EqualOp : Hip_DpsOp_Broadcast<"equal", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Element-wise equality comparison: c = (a == b)";
  let description = [{
    Compares two input tensors element-wise for equality.
    Output is a boolean tensor (i1) with the same broadcast shape.
    Implements the standard ONNX Equal operator.

    Supports multidirectional (Numpy-style) broadcasting.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.equal(%ctx) ins(%a, %b : memref<3x4xf32, 1>, memref<3x4xf32, 1>)
                    outs(%c : memref<3x4xi1, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_AndOp : Hip_DpsOp_Broadcast<"and", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Element-wise logical AND: c = a && b";
  let description = [{
    Computes element-wise logical AND of two boolean tensors (i1).
    Implements the standard ONNX And operator.

    Supports multidirectional (NumPy-style) broadcasting between `lhs`
    and `rhs`. Both inputs and the output have boolean (i1) element type.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.and(%ctx) ins(%a, %b : memref<3x4xi1, 1>, memref<3x4xi1, 1>)
                  outs(%c : memref<3x4xi1, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_OrOp : Hip_DpsOp_Broadcast<"or", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Element-wise logical OR: c = a || b";
  let description = [{
    Computes element-wise logical OR of two boolean tensors (i1).
    Implements the standard ONNX Or operator.

    Supports multidirectional (NumPy-style) broadcasting between `lhs`
    and `rhs`. Both inputs and the output have boolean (i1) element type.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.or(%ctx) ins(%a, %b : memref<3x4xi1, 1>, memref<3x4xi1, 1>)
                 outs(%c : memref<3x4xi1, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

class Hip_BinaryBitwiseOp<string mnemonic, string formula> :
    Hip_DpsOp_Broadcast<mnemonic, ["A", "B"], "C"> {
  let summary = formula;
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$A,
    Hip_TensorOrMemRef:$B,
    Hip_TensorOrMemRef:$C
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $A `,` $B `:` type($A) `,` type($B) `)`
    `outs` `(` $C `:` type($C) `)` attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_BitwiseAndOp : Hip_BinaryBitwiseOp<"bitwise_and", "C = A & B">;
def Hip_BitwiseOrOp : Hip_BinaryBitwiseOp<"bitwise_or", "C = A | B">;
def Hip_BitwiseXorOp : Hip_BinaryBitwiseOp<"bitwise_xor", "C = A ^ B">;

def Hip_BitwiseNotOp : Hip_DpsOp_AutoReifyInfer<"bitwise_not", "Y"> {
  let summary = "Y = ~X";
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$X,
    Hip_TensorOrMemRef:$Y
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $X `:` type($X) `)`
    `outs` `(` $Y `:` type($Y) `)` attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_IsNaNOp : Hip_DpsOp_AutoReifyInfer<"isnan", "Y"> {
  let summary = "Element-wise NaN test: y = isnan(x)";
  let description = [{
    Returns which elements of the input are NaN.
    Implements the standard ONNX IsNaN operator.

    Formula: Y = isnan(X)

    The input is a floating-point tensor (f16, bf16, f32, or f64). The
    output is a 1-byte boolean with the same shape. ONNX bool is `i1` in
    hand-written IR and `ui8` in the ORT/morphizen frontend; both are one
    byte per element and are accepted by `hip.where`.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.isnan(%ctx) ins(%x : memref<24x20x1x1xf16, 1>)
                    outs(%y : memref<24x20x1x1xui8, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_NotOp : Hip_DpsOp_AutoReifyInfer<"not", "Y"> {
  let summary = "Element-wise logical NOT: y = !x";
  let description = [{
    Computes the logical NOT of each element (boolean/i1).
    Implements the standard ONNX Not operator.

    Formula: Y = !X

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.not(%ctx) ins(%x : memref<3x4xi1, 1>)
                  outs(%y : memref<3x4xi1, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_CosOp : Hip_DpsOp_AutoReifyInfer<"cos", "Y"> {
  let summary = "Element-wise cosine: y = cos(x)";
  let description = [{
    Computes the cosine of each element.
    Implements the standard ONNX Cos operator.

    Formula: Y = cos(X)

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.cos(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                  outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ErfOp : Hip_DpsOp_AutoReifyInfer<"erf", "Y"> {
  let summary = "Element-wise error function: y = erf(x)";
  let description = [{
    Computes the Gauss error function of each element.
    Implements the standard ONNX Erf operator.

    Formula: Y = erf(X)

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.erf(%ctx) ins(%x : memref<1x128x200x200xf32, 1>)
                  outs(%y : memref<1x128x200x200xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SinOp : Hip_DpsOp_AutoReifyInfer<"sin", "Y"> {
  let summary = "Element-wise sine: y = sin(x)";
  let description = [{
    Computes the sine of each element.
    Implements the standard ONNX Sin operator.

    Formula: Y = sin(X)

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.sin(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                  outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_CeilOp : Hip_DpsOp_AutoReifyInfer<"ceil", "Y"> {
  let summary = "Element-wise ceiling: y = ceil(x)";
  let description = [{
    Rounds each element upward to the nearest integer.
    Implements the standard ONNX Ceil operator.

    Formula: Y = ceil(X)

    Lowered via the unified unary elementwise path (wrap_ceil).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.ceil(%ctx) ins(%x : memref<3x4xf32, 1>)
                   outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_RoundOp : Hip_DpsOp_AutoReifyInfer<"round", "Y"> {
  let summary = "Element-wise round-ties-to-even: y = round(x)";
  let description = [{
    Rounds each element to the nearest integer; halfway cases go to the
    nearest even integer (ONNX Round).

    Formula: Y = round_ties_to_even(X)

    Lowered via the unified unary elementwise path (wrap_round).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.round(%ctx) ins(%x : memref<3x4xf32, 1>)
                    outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_AtanOp : Hip_DpsOp_AutoReifyInfer<"atan", "Y"> {
  let summary = "Element-wise arctangent: y = atan(x)";
  let description = [{
    Computes the arctangent of each element.
    Implements the standard ONNX Atan operator.

    Formula: Y = atan(X)

    Lowered via the unified unary elementwise path (wrap_atan).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.atan(%ctx) ins(%x : memref<3x4xf32, 1>)
                   outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_FloorOp : Hip_DpsOp_AutoReifyInfer<"floor", "Y"> {
  let summary = "Element-wise floor: y = floor(x)";
  let description = [{
    Rounds each element downward to the nearest integer.
    Implements the standard ONNX Floor operator.

    Formula: Y = floor(X)

    Lowered via the unified unary elementwise path (wrap_floor).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.floor(%ctx) ins(%x : memref<3x4xf32, 1>)
                    outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ExpOp : Hip_DpsOp_AutoReify<"exp"> {
  let summary = "Element-wise natural exponential: y = exp(x)";
  let description = [{
    Computes the natural exponential of each element.
    Implements the standard ONNX Exp operator.

    Formula: Y = exp(X)

    Lowered via the unified unary elementwise path (wrap_exp).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.exp(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                  outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_LogOp : Hip_DpsOp_AutoReify<"log"> {
  let summary = "Element-wise natural logarithm: y = log(x)";
  let description = [{
    Computes the natural logarithm of each element.
    Implements the standard ONNX Log operator.

    Formula: Y = log(X)

    Lowered via the unified unary elementwise path (wrap_log).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.log(%ctx) ins(%x : memref<1x128x512xf32, 1>)
                  outs(%y : memref<1x128x512xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_AbsOp : Hip_DpsOp_AutoReifyInfer<"abs", "Y"> {
  let summary = "Element-wise absolute value: y = abs(x)";
  let description = [{
    Computes the absolute value of each element.
    Implements the standard ONNX Abs operator.

    Formula: Y = abs(X)

    Lowered via the unified unary elementwise path (wrap_abs).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.abs(%ctx) ins(%x : memref<3x4xf32, 1>)
                  outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_NegOp : Hip_DpsOp_AutoReifyInfer<"neg", "Y"> {
  let summary = "Element-wise negation: y = -x";
  let description = [{
    Negates each element of the input tensor.
    Implements the standard ONNX Neg operator.

    Formula: Y = -X

    Lowered via the unified unary elementwise path (wrap_neg).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.neg(%ctx) ins(%x : memref<3x4xf32, 1>)
                  outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SubOp : Hip_DpsOp_Broadcast<"sub", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Elementwise subtraction";
  let description = [{
    Performs elementwise subtraction: output = lhs - rhs

    Both inputs must have the same shape. Broadcasting is not currently supported
    and must be handled before conversion to HIP dialect.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.sub(%ctx) ins(%lhs, %rhs : memref<1x1xi64, 1>, memref<1x1xi64, 1>)
                  outs(%output : memref<1x1xi64, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_WhereOp : Hip_DpsOp_Broadcast<"where",
                                      /*operandGetters=*/["Condition", "X", "Y"]> {
  let summary = "Elementwise selection: output = condition ? x : y";
  let description = [{
    Implements ONNX Where: output[i] = condition[i] ? x[i] : y[i].

    Supports multidirectional (NumPy-style) broadcasting between condition,
    x and y. Each operand's shape is broadcast to the output shape; dims of
    1 are broadcast against larger dims of the other operands.

    The condition tensor must have a boolean (i1) element type. The x and y
    tensors must share the same element type, which is also the output type.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.where(%ctx) ins(%cond, %x, %y :
                        memref<1x4xi1, 1>,
                        memref<2x1xf32, 1>,
                        memref<2x4xf32, 1>)
                    outs(%out : memref<2x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$condition,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $condition `,` $x `,` $y `:`
        type($condition) `,` type($x) `,` type($y) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_CastOp : Hip_DpsOp_AutoReifyInfer<"cast"> {
  let summary = "Type conversion operation";
  let description = [{
    Converts input tensor from one data type to another.

    Input and output may have different element types but the same shape.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.cast(%ctx) ins(%input : memref<128x256xf32, 1>)
                   outs(%output : memref<128x256xf16, 1>) {to = 10 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    I64Attr:$to
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input of a cast to its own type, and folds a widening and
  // narrowing cast pair around ops that only move elements. See
  // lib/Dialect/Hip/IR/HipCastCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_ReduceSumOp : Hip_DpsOp_Reduction<"reduce_sum"> {
  let summary = "Reduce tensor by summing along axes";
  let description = [{
    Computes the sum of input tensor elements along the specified axes.
    Implements the ONNX ReduceSum operator (opset 13+).

    Uses destination-passing style: output buffer is provided as argument.

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    With the `qdq_*` attributes (see Hip_QdqIoAttrs) `data` and `output` hold
    quantized codes of one 8- or 16-bit storage type. The kernel adds the codes
    of a slice as integers, so the sum is exact, and converts once:
    `saturate(round(M * (SUM - n * qdq_input_zp)) + qdq_output_zp)` with
    `M = qdq_input_scale / qdq_output_scale` and n the elements of a slice.

    Example:
    ```mlir
    hip.reduce_sum(%ctx) ins(%data, %axes : memref<1x128xi64, 1>, memref<i64, 1>)
                         outs(%output : memref<1x1xi64, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  ), Hip_QdqIoAttrs);

  // The float forms, without the qdq_* attributes: with the result type
  // inferred, and with it given.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$data,
                   "::mlir::Value":$axes, "::mlir::Value":$output,
                   "::mlir::IntegerAttr":$keepdims,
                   "::mlir::IntegerAttr":$noop_with_empty_axes,
                   "::mlir::DenseI64ArrayAttr":$reduced_axes), [{
      build($_builder, $_state, ctx, data, axes, output, keepdims,
            noop_with_empty_axes, reduced_axes, ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::mlir::Value":$ctx,
                   "::mlir::Value":$data, "::mlir::Value":$axes,
                   "::mlir::Value":$output, "::mlir::IntegerAttr":$keepdims,
                   "::mlir::IntegerAttr":$noop_with_empty_axes,
                   "::mlir::DenseI64ArrayAttr":$reduced_axes), [{
      build($_builder, $_state, resultTypes, ctx, data, axes, output, keepdims,
            noop_with_empty_axes, reduced_axes, ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input when every reduced axis has extent 1. See
  // lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp.
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def Hip_ReduceMeanOp : Hip_DpsOp_Reduction<"reduce_mean"> {
  let summary = "Reduce tensor by averaging along axes";
  let description = [{
    Computes the mean of input tensor elements along the specified axes.
    Implements the ONNX ReduceMean operator (opset 18+).

    Uses destination-passing style: output buffer is provided as argument.

    The division by the reduced-element count is performed inside the runtime
    kernel (`reduce_size = num_input / num_output`), so this op is tolerant of
    a dynamic reduce axis -- no compile-time static reduce dim is required.
    Result dims are refined post-conversion by `--hip-infer-shapes` through the
    upstream MLIR `ReifyRankedShapedTypeOpInterface` / `InferTypeOpInterface`
    that `Hip_DpsOp_Reduction` implements (no ONNX-level shape refinement
    needed).

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    With the `qdq_*` attributes (see Hip_QdqIoAttrs) `data` and `output` hold
    quantized codes of one 8- or 16-bit storage type. The kernel adds the codes
    of a slice as integers, so the sum is exact, and converts once:
    `saturate(round(M * (SUM / n - qdq_input_zp)) + qdq_output_zp)` with
    `M = qdq_input_scale / qdq_output_scale` and n the elements of a slice.

    Example:
    ```mlir
    hip.reduce_mean(%ctx) ins(%data, %axes : memref<1x128xf16, 1>, memref<i64, 1>)
                          outs(%output : memref<1x1xf16, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  ), Hip_QdqIoAttrs);

  // The float forms, without the qdq_* attributes: with the result type
  // inferred, and with it given.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$ctx, "::mlir::Value":$data,
                   "::mlir::Value":$axes, "::mlir::Value":$output,
                   "::mlir::IntegerAttr":$keepdims,
                   "::mlir::IntegerAttr":$noop_with_empty_axes,
                   "::mlir::DenseI64ArrayAttr":$reduced_axes), [{
      build($_builder, $_state, ctx, data, axes, output, keepdims,
            noop_with_empty_axes, reduced_axes, ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::mlir::Value":$ctx,
                   "::mlir::Value":$data, "::mlir::Value":$axes,
                   "::mlir::Value":$output, "::mlir::IntegerAttr":$keepdims,
                   "::mlir::IntegerAttr":$noop_with_empty_axes,
                   "::mlir::DenseI64ArrayAttr":$reduced_axes), [{
      build($_builder, $_state, resultTypes, ctx, data, axes, output, keepdims,
            noop_with_empty_axes, reduced_axes, ::mlir::FloatAttr(),
            ::mlir::IntegerAttr(), ::mlir::FloatAttr(), ::mlir::IntegerAttr());
    }]>
  ];

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input when every reduced axis has extent 1. See
  // lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp.
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def Hip_ReduceL2Op : Hip_DpsOp_Reduction<"reduce_l2"> {
  let summary = "Reduce tensor by L2 norm along axes";
  let description = [{
    Computes the L2 norm (Euclidean norm) of input tensor elements along the
    specified axes: output = sqrt(sum(x^2)). Implements the ONNX ReduceL2
    operator (opset 18+).

    Uses destination-passing style: output buffer is provided as argument.
    The sum-of-squares and sqrt are performed inside the runtime kernel
    (`reduce_size = num_input / num_output`), so this op is tolerant of a
    dynamic reduce axis.

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    Example:
    ```mlir
    hip.reduce_l2(%ctx) ins(%data, %axes : memref<128x3x256x32xf16, 1>, memref<1xi64, 1>)
                         outs(%output : memref<128x3x256x1xf16, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ReduceMaxOp : Hip_DpsOp_Reduction<"reduce_max"> {
  let summary = "Reduce tensor by taking maximum along axes";
  let description = [{
    Computes the max of input tensor elements along the specified axes.
    Implements the ONNX ReduceMax operator (opset 18+).

    Uses destination-passing style: output buffer is provided as argument.

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    Example:
    ```mlir
    hip.reduce_max(%ctx) ins(%data, %axes : memref<1x128xi64, 1>, memref<i64, 1>)
                         outs(%output : memref<1x1xi64, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input when every reduced axis has extent 1. See
  // lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_ReduceMinOp : Hip_DpsOp_Reduction<"reduce_min"> {
  let summary = "Reduce tensor by taking minimum along axes";
  let description = [{
    Computes the min of input tensor elements along the specified axes.
    Implements the ONNX ReduceMin operator (opset 18+).

    Uses destination-passing style: output buffer is provided as argument.

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    Example:
    ```mlir
    hip.reduce_min(%ctx) ins(%data, %axes : memref<1x128xi64, 1>, memref<i64, 1>)
                         outs(%output : memref<1x1xi64, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input when every reduced axis has extent 1. See
  // lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

// ===== Causal Conv with State ================================================

def Hip_CausalConvWithStateOp : Hip_DpsOp_AutoReify<"causal_conv_with_state", [AttrSizedOperandSegments, OpStateOpInterface]> {
  let summary = "Stateful causal depthwise convolution";
  let description = [{
    Causal depthwise convolution with carry state for incremental decoding.

    Used by Gated DeltaNet and Mamba-style state-space architectures as a
    preprocessing step. Replaces the 3-op pattern (Concat + Conv + Slice)
    with a single fused operation.

    The convolution is causal (looks only at current and past positions along
    the last spatial dimension) and depthwise (each channel is convolved
    independently with its own kernel).

    Input layout is channels-first, (batch_size, channels, ...), unless
    `channels_last` is set, in which case 1D input is (batch_size, seq_len,
    channels). Weight layout: (channels, 1, k_1, ...) for depthwise
    convolution. The carry state stores the last (k-1) positions along the
    causal axis for incremental decode, and is (batch, channels, k-1) under
    either `channels_last` setting -- only input and output are permuted, so
    that layout change never invalidates a carried state.

    `channels_last` exists because the surrounding graph is channels-last: a
    channels-first convolution has to be bracketed by a Transpose pair, and at
    the Qwen3.6 footprint that pair costs more than the convolution it serves.
    The canonicalizer sets the attribute while absorbing both Transposes.
    Only ndim=1 is supported channels-last.

    `state_channels_last` additionally moves the carry state to (batch,
    state_len, channels), the ONNX `channels_last = 1` layout. It requires
    `channels_last`. `dilation` spaces the kernel taps along the sequence axis:
    tap j of output t reads position t - (k-1-j) * dilation, and the carry
    state holds state_len = (k-1) * dilation positions. `dilation` > 1 requires
    `state_channels_last`.

    Example (1D):
    ```mlir
    hip.causal_conv_with_state(%ctx)
        ins(%input, %weight : tensor<1x64x128xf16>, tensor<64x1x4xf16>)
        bias(%bias : tensor<64xf16>)
        past_state(%past_state : tensor<1x64x3xf16>)
        outs(%output, %present_state :
             tensor<1x64x128xf16>, tensor<1x64x3xf16>)
        {activation = "silu", ndim = 1 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,

    // Required inputs
    Hip_TensorOrMemRef:$input,           // (batch, channels, ...)
    Hip_TensorOrMemRef:$weight,          // (channels, 1, k_1, ...)

    // Optional inputs
    Optional<Hip_TensorOrMemRef>:$bias,        // (channels)
    Optional<Hip_TensorOrMemRef>:$past_state,  // (batch, channels, k-1)

    // DPS output buffers
    Hip_TensorOrMemRef:$output,          // same shape as input
    Hip_TensorOrMemRef:$present_state,   // (batch, channels, k-1)

    // Attributes
    DefaultValuedAttr<StrAttr, "\"none\"">:$activation,  // "none", "silu", "swish"
    DefaultValuedAttr<I64Attr, "1">:$ndim,               // 1, 2, or 3
    DefaultValuedAttr<BoolAttr, "false">:$channels_last,  // input/output (B, L, C)
    DefaultValuedAttr<I64Attr, "1">:$dilation,
    DefaultValuedAttr<BoolAttr, "false">:$state_channels_last  // state (B, S, C)
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $weight `:` type($input) `,` type($weight)
    `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    (`past_state` `(` $past_state^ `:` type($past_state) `)`)?
    `outs` `(`
        $output `,` $present_state
        `:`
        type($output) `,` type($present_state)
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Absorbs a surrounding [0,2,1] Transpose pair into `channels_last`.
  // See lib/Dialect/Hip/IR/HipCausalConvCanonicalize.cpp.
  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  // OpStateOpInterface: construct this instance's per-session MIOpen
  // descriptor/algo cache (CausalConvState). No compile-time params — the
  // cache fills lazily per shape. The construct fn stores the state into
  // op_states[slot] itself.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_causal_conv_with_state", {});
    }
  }];
}

// Packed, token-major sibling of causal_conv_with_state.
def Hip_VarlenCausalConvWithStateOp :
    Hip_DpsOp_AutoReify<"varlen_causal_conv_with_state"> {
  let summary = "Packed variable-length stateful causal depthwise convolution";
  let description = [{
    Depthwise causal convolution over a packed, token-major batch of
    variable-length sequences.

    `input` and `output` are [total_tokens, channels].
    `cumulative_sequence_length` is [batch + 1]: sequence b occupies the
    half-open token range
    [cumulative_sequence_length[b], cumulative_sequence_length[b + 1]), with
    cumulative_sequence_length[0] = 0, cumulative_sequence_length[batch] =
    total_tokens and non-decreasing entries. An empty sequence produces no
    output and its `final_state` equals its `initial_state`. `weight` is
    [channels, 1, kernel_size] and `bias`, when present, is [channels]. The
    convolution never reads across a sequence boundary.

    `initial_state` is the carry state before each sequence and `final_state`
    the carry state after its last token. A carry state is the state_len most
    recent raw input samples, oldest first. Both are
    [batch, channels, state_len] with
    state_len = (kernel_size - 1) * dilation, `final_state` is fully written,
    and the two may share one allocation.

    Tap j of local token t reads local position
    t - (kernel_size - 1 - j) * dilation; positions before the sequence's
    first token are taken from `initial_state`. `activation` is none, silu,
    or swish.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$weight,
    Hip_TensorOrMemRef:$cumulative_sequence_length,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$initial_state,
    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$final_state,
    DefaultValuedAttr<StrAttr, "\"none\"">:$activation,
    DefaultValuedAttr<I64Attr, "1">:$dilation
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $weight `,` $cumulative_sequence_length `,` $initial_state
        `:`
        type($input) `,` type($weight) `,` type($cumulative_sequence_length)
        `,` type($initial_state)
    `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(`
        $output `,` $final_state
        `:`
        type($output) `,` type($final_state)
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

// ===== N-gram Hash Mapping ===================================================

def Hip_NGramHashMappingOp : Hip_DpsOp_AutoReify<"ngram_hash_mapping",
    [AttrSizedOperandSegments]> {
  let summary = "N-gram token hashing (com.microsoft NGramHashMapping)";
  let description = [{
    Implements the com.microsoft NGramHashMapping operator (Engram). With
    `N = max_ngram_size`, `L = N - 1` and `H = L * n_head_per_ngram`, each
    position `t` of `input_ids` [B, S] produces `H` ids in `hash_ids`
    [B, S, H]. Columns are grouped by n-gram order (n = 2 first), each group
    holding `n_head_per_ngram` heads:

      mix_n  = XOR_{k < n} (token[t - k] * multipliers[k])
      out[h] = PositiveMod(mix_n, vocab_sizes[h]) + head_offsets[h]

    Multiplication and offset addition wrap in the unsigned type of the same
    width. A head with `vocab_sizes[h] <= 0` outputs 0.

    Tokens before `t` come from `past_ids` [B, L] (right-aligned history)
    followed by `input_ids`. Missing history reads as the fill value:
    `eos_token_id` when present, else `pad_id`. The nearest boundary in
    [t - L, t - 1] replaces that position and everything older with the fill
    value; the current token is never replaced. A boundary is an EOS token
    (only when `reset_on_eos` is non-zero and `eos_token_id` is present,
    `past_ids` included) or a change of `segment_ids` between adjacent
    positions of `input_ids`.

    The optional second DPS output `present_ids` [B, L] receives the last `L`
    raw tokens of the history followed by `input_ids`. It may alias
    `past_ids`.

    Element type T is i32 or i64 for every operand and output except
    `segment_ids` (i32). `eos_token_id` is rank 0.

    Example:
    ```mlir
    hip.ngram_hash_mapping(%ctx)
        ins(%ids, %mult, %vocab : memref<1x16xi64, 1>, memref<3xi64, 1>,
                                  memref<16xi64, 1>)
        past_ids(%past : memref<1x2xi64, 1>)
        head_offsets(%off : memref<16xi64, 1>)
        eos_token_id(%eos : memref<i64, 1>)
        outs(%hash, %present : memref<1x16x16xi64, 1>, memref<1x2xi64, 1>)
        {max_ngram_size = 3 : i64, n_head_per_ngram = 8 : i64,
         pad_id = 248044 : i64, reset_on_eos = 1 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input_ids,
    Hip_TensorOrMemRef:$multipliers,
    Hip_TensorOrMemRef:$vocab_sizes,
    Optional<Hip_TensorOrMemRef>:$past_ids,
    Optional<Hip_TensorOrMemRef>:$head_offsets,
    Optional<Hip_TensorOrMemRef>:$eos_token_id,
    Optional<Hip_TensorOrMemRef>:$segment_ids,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$max_ngram_size,
    I64Attr:$n_head_per_ngram,
    I64Attr:$pad_id,
    DefaultValuedAttr<I64Attr, "0">:$reset_on_eos
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input_ids `,` $multipliers `,` $vocab_sizes `:`
        type($input_ids) `,` type($multipliers) `,` type($vocab_sizes) `)`
    (`past_ids` `(` $past_ids^ `:` type($past_ids) `)`)?
    (`head_offsets` `(` $head_offsets^ `:` type($head_offsets) `)`)?
    (`eos_token_id` `(` $eos_token_id^ `:` type($eos_token_id) `)`)?
    (`segment_ids` `(` $segment_ids^ `:` type($segment_ids) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

// ===== Group Query Attention =================================================

def Hip_GqaOp : Hip_DpsOp_AutoReify<"gqa", [AttrSizedOperandSegments, OpStateOpInterface]> {
  let summary = "Group Query Attention - Full MS spec implementation";
  let description = [{
    Complete implementation of com.microsoft.GroupQueryAttention (v1) specification.

    Supported features:
    - Grouped-query/Multi-query attention (GQA/MQA)
    - KV cache (BNSH format, supports past/present buffer sharing)
    - RoPE (rotary position embedding, supports cos/sin cache + position_ids)
    - Attention bias (ALiBi, T5 relative position bias, etc.)
    - Local / sliding-window attention
    - KV cache quantization (float8/int8/int4, per-tensor/per-channel)
    - Smooth softmax (numerical stability optimization)
    - Debug output (QK matrix visualization)

    Cache format: BNSH (batch_size, num_heads, seq_len, head_size)

    MS spec reference:
    https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftgroupqueryattention

    Example:
    ```mlir
    hip.gqa(%ctx)
        ins(%query, %key, %value, %past_key, %past_value,
            %seqlens_k, %total_seq_len :
            tensor<1x128x4096xf16>, ...)
        outs(%output, %present_key, %present_value :
             tensor<1x128x4096xf16>, ...)
        {num_heads = 32, kv_num_heads = 8, scale = 0.0884}
    ```
  }];

  let arguments = (ins
    // Internal context (HIP-specific, not ONNX spec)
    Hip_ContextType:$ctx,

    // === MS GQA Standard Inputs (spec order 1-14) ===

    // Input 1: query (required)
    Hip_TensorOrMemRef:$query,

    // Inputs 2-3: key/value (optional - supports packed QKV)
    Optional<Hip_TensorOrMemRef>:$key,
    Optional<Hip_TensorOrMemRef>:$value,

    // Inputs 4-5: past KV cache (optional - first inference has no past)
    Optional<Hip_TensorOrMemRef>:$past_key,
    Optional<Hip_TensorOrMemRef>:$past_value,

    // Inputs 6-7: sequence length info (required)
    Hip_TensorOrMemRef:$seqlens_k,        // 1D (batch_size)
    Hip_TensorOrMemRef:$total_seq_len,    // Scalar

    // Inputs 8-10: RoPE related (optional)
    Optional<Hip_TensorOrMemRef>:$cos_cache,      // 2D (max_seq_len, head_size/2)
    Optional<Hip_TensorOrMemRef>:$sin_cache,      // 2D (max_seq_len, head_size/2)
    Optional<Hip_TensorOrMemRef>:$position_ids,   // 2D (batch, seq_len), int64

    // Input 11: attention bias (optional - ALiBi etc.)
    Optional<Hip_TensorOrMemRef>:$attention_bias, // 4D (batch/1, heads/1, seq_q, seq_kv)

    // Input 12: smooth softmax factor (optional)
    Optional<Hip_TensorOrMemRef>:$head_sink,      // 1D (num_heads)

    // Inputs 13-14: KV cache quantization scale (optional)
    Optional<Hip_TensorOrMemRef>:$k_scale,        // Broadcastable to present_key shape
    Optional<Hip_TensorOrMemRef>:$v_scale,        // Broadcastable to present_value shape

    // HIP extension (not in the MS spec): an additive fp16 bias per key,
    // [batch, total_seq_len], added to every query row's scores on top of the
    // causal and window masks. It carries a key-padding mask in a form the
    // fused flash kernels apply directly, which a full attention_bias is not.
    Optional<Hip_TensorOrMemRef>:$key_bias,

    // === DPS-style output buffers ===
    Hip_TensorOrMemRef:$output,        // 3D (batch, seq_len, hidden_size)
    Hip_TensorOrMemRef:$present_key,   // 4D BNSH format
    Hip_TensorOrMemRef:$present_value, // 4D BNSH format
    Optional<Hip_TensorOrMemRef>:$output_qk,  // Optional QK matrix output (debug)

    // === MS GQA Standard Attributes ===

    // Required attributes
    I64Attr:$num_heads,           // Query head count
    I64Attr:$kv_num_heads,        // KV head count (GQA core)

    // Optional attributes (with defaults)
    DefaultValuedAttr<F32Attr, "0.0">:$scale,  // 0.0 = auto-compute 1/√head_size at runtime (matches ORT sentinel)
    DefaultValuedAttr<I64Attr, "0">:$do_rotary,
    DefaultValuedAttr<I64Attr, "0">:$rotary_interleaved,
    DefaultValuedAttr<F32Attr, "0.0">:$softcap,
    DefaultValuedAttr<I64Attr, "-1">:$local_window_size,
    DefaultValuedAttr<I64Attr, "0">:$smooth_softmax,
    DefaultValuedAttr<I64Attr, "0">:$qk_output,  // 0=no output, 1=before softmax, 2=after softmax

    // Quantization related attributes
    DefaultValuedAttr<StrAttr, "\"NONE\"">:$k_quant_type,  // "NONE"/"PER_TENSOR"/"PER_CHANNEL"
    DefaultValuedAttr<StrAttr, "\"NONE\"">:$v_quant_type,
    DefaultValuedAttr<I64Attr, "8">:$kv_cache_bit_width,  // 8 or 4

    // Whisper / bidirectional-attention enabler: when true, the causal mask
    // step in the runtime is skipped. Default false preserves all existing
    // Llama / gpt-oss callers' behaviour.
    DefaultValuedAttr<BoolAttr, "false">:$no_causal,

    // HIP extension: every seqlens_k entry is total_seq_len - 1. A converter
    // that broadcasts one host-computed length to [batch] on the device sets
    // it, so HIP-to-LLVM can still forward the host-written total_seq_len and
    // the runtime skips its seqlens_k readback.
    UnitAttr:$uniform_seqlens_k
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query
        ( `,` $key^ )?
        ( `,` $value^ )?
        ( `,` $past_key^ )?
        ( `,` $past_value^ )?
        `,` $seqlens_k `,` $total_seq_len
        ( `,` $cos_cache^ )?
        ( `,` $sin_cache^ )?
        ( `,` $position_ids^ )?
        ( `,` $attention_bias^ )?
        ( `,` $head_sink^ )?
        ( `,` $k_scale^ )?
        ( `,` $v_scale^ )?
        `:`
        type($query)
        ( `,` type($key)^ )?
        ( `,` type($value)^ )?
        ( `,` type($past_key)^ )?
        ( `,` type($past_value)^ )?
        `,` type($seqlens_k) `,` type($total_seq_len)
        ( `,` type($cos_cache)^ )?
        ( `,` type($sin_cache)^ )?
        ( `,` type($position_ids)^ )?
        ( `,` type($attention_bias)^ )?
        ( `,` type($head_sink)^ )?
        ( `,` type($k_scale)^ )?
        ( `,` type($v_scale)^ )?
    `)`
    ( `key_bias` `(` $key_bias^ `:` type($key_bias) `)` )?
    `outs` `(`
        $output `,` $present_key `,` $present_value
        ( `,` $output_qk^ )?
        `:`
        type($output) `,` type($present_key) `,` type($present_value)
        ( `,` type($output_qk)^ )?
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // OpStateOpInterface: construct this GQA instance's per-session hipBLASLt
  // GEMM descriptor/algo cache (GqaState). No compile-time params — the cache
  // fills lazily per GEMM shape. The construct fn stores the state into
  // op_states[slot] itself.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_gqa", {});
    }
  }];

  let hasVerifier = 1;
}

// ===== Paged Attention (com.microsoft) =======================================

def Hip_PagedAttentionOp : Hip_DpsOp_AutoReify<"paged_attention",
    [AttrSizedOperandSegments]> {
  let summary = "PagedAttention (com.microsoft)";
  let description = [{
    Causal attention over a block-based KV cache for packed, variable-length
    requests. Tokens of all requests share one axis: request b owns query rows
    [cumulative_sequence_length[b], cumulative_sequence_length[b + 1]) and has
    past_seqlens[b] tokens already in the cache.

    Shapes, with head_size = key_cache dim 3. query, key, value, output and
    the caches share one element type (f16):
      query         [T, num_heads * head_size], or, when key and value are
                    absent, query, key and value packed along dim 1 as
                    [T, (num_heads + 2 * kv_num_heads) * head_size]
      key, value    [T, kv_num_heads * head_size]
      key_cache,
      value_cache   [num_blocks, block_size, kv_num_heads, head_size]
      cumulative_sequence_length  i32 [B + 1]
      past_seqlens                i32 [B]
      block_table                 i32 [B, max_blocks_per_sequence]
      output        [T, num_heads * head_size]

    The new keys and values of request b are written to cache positions
    past_seqlens[b] + i, resolved through block_table. `key_cache_out` and
    `value_cache_out` are the updated caches, with the same shape and element
    type as `key_cache` and `value_cache`. They may be the same buffers as
    the inputs, in which case the update is done in place. Otherwise each holds
    the whole updated cache, including the blocks this op does not write.
    `attention_metadata` is an optional host-side hint that does not change
    the result.

    `cos_cache` and `sin_cache` are [max_total_seqlen, head_size / 2] tables
    that are read only when `do_rotary` is 1, in which case both are required.
    `rotary_interleaved` selects the interleaved rotation pattern.
    `local_window_size` >= 0 limits each token to that many preceding tokens,
    and -1 means unused. `scale` = 0 means 1 / sqrt(head_size).
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,

    Hip_TensorOrMemRef:$query,
    Optional<Hip_TensorOrMemRef>:$key,
    Optional<Hip_TensorOrMemRef>:$value,
    Hip_TensorOrMemRef:$key_cache,
    Hip_TensorOrMemRef:$value_cache,
    Hip_TensorOrMemRef:$cumulative_sequence_length,
    Hip_TensorOrMemRef:$past_seqlens,
    Hip_TensorOrMemRef:$block_table,
    Optional<Hip_TensorOrMemRef>:$cos_cache,
    Optional<Hip_TensorOrMemRef>:$sin_cache,
    Optional<Hip_TensorOrMemRef>:$attention_metadata,

    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$key_cache_out,
    Hip_TensorOrMemRef:$value_cache_out,

    I64Attr:$num_heads,
    I64Attr:$kv_num_heads,
    DefaultValuedAttr<I64Attr, "0">:$do_rotary,
    DefaultValuedAttr<I64Attr, "0">:$rotary_interleaved,
    DefaultValuedAttr<I64Attr, "-1">:$local_window_size,
    DefaultValuedAttr<F32Attr, "0.0">:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query `,` $key_cache `,` $value_cache `,`
        $cumulative_sequence_length `,` $past_seqlens `,` $block_table
        `:`
        type($query) `,` type($key_cache) `,` type($value_cache) `,`
        type($cumulative_sequence_length) `,` type($past_seqlens) `,`
        type($block_table)
    `)`
    (`key` `(` $key^ `:` type($key) `)`)?
    (`value` `(` $value^ `:` type($value) `)`)?
    (`cos` `(` $cos_cache^ `:` type($cos_cache) `)`)?
    (`sin` `(` $sin_cache^ `:` type($sin_cache) `)`)?
    (`metadata` `(` $attention_metadata^ `:` type($attention_metadata) `)`)?
    `outs` `(`
        $output `,` $key_cache_out `,` $value_cache_out
        `:`
        type($output) `,` type($key_cache_out) `,`
        type($value_cache_out)
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

// ===== Multi-head Latent Attention ===========================================

def Hip_MlaAttentionOp : Hip_DpsOp_AutoReifyInfer<"mla_attention", "Output",
    [AttrSizedOperandSegments, OpStateOpInterface]> {
  let summary = "Causal attention over a latent (MLA) KV cache";
  let description = [{
    Multi-head latent attention reading a compressed cache. Each cache row is
    [c (kv_lora_rank), k_r (qk_rope_dim)]: c is a latent vector and k_r a
    key part shared by all heads. Per head h the keys and values the row
    stands for are

      K_h = [c @ k_b_h, k_r]    (qk_nope_dim + qk_rope_dim)
      V_h = c @ v_b_h           (v_dim)

    and the result is causal softmax(scale * Q_h K_h^T) V_h with the queries
    at the last S positions of the T cached rows.

    `k_b` and `v_b` are the up-projections in one of two forms, selected by
    `block_size`:
      * 0: fp16 [kv_lora_rank, num_heads * dim] (a MatMul weight).
      * > 0: int4 MatMulNBits [num_heads * dim, kv_lora_rank / block_size,
        block_size / 2] with fp16 scales [num_heads * dim * blocks] and
        optional zero points `k_b_zero_points` / `v_b_zero_points`, packed
        two 4-bit values per byte as MatMulNBits stores them
        (num_heads * dim * ceil(blocks / 2) uint8). Without them the zero
        point is 8.

    The runtime picks the evaluation order per call from S: S > 1 expands
    K/V once and runs head_dim (qk_nope_dim + qk_rope_dim) attention, S == 1
    multiplies the queries into the latent space, attends over the cache
    directly (one KV head, head_dim kv_lora_rank + qk_rope_dim) and applies
    v_b afterwards. Both orders compute the same function. The expanded
    attention uses one head dim, so v_dim must equal qk_nope_dim +
    qk_rope_dim.

    `cache` is [B, 1, T, kv_lora_rank + qk_rope_dim] and holds exactly T
    valid rows unless `kv_seqlen` ([B] int64) is given: then the cache is a
    buffer whose first Tv = kv_seqlen[b] rows are valid (ONNX Attention's
    nonpad_kv_seqlen) and T below means Tv. As for hip.gqa_cached, a length
    outside [S, T] fails the run through the session's device error flag and
    is read clamped into that range, and dims the verifier cannot compare
    because one side is dynamic are compared at runtime.

    Query row i attends to cache rows 0 .. T - S + i.

    Example:
    ```mlir
    hip.mla_attention(%ctx)
        ins(%q, %cache, %k_b, %v_b : tensor<1x?x4096xf16>,
            tensor<1x1x?x320xf16>, tensor<2048x2x64xui8>,
            tensor<4096x2x64xui8>)
        k_b_scales(%k_s : tensor<4096xf16>)
        v_b_scales(%v_s : tensor<8192xf16>)
        outs(%out : tensor<1x?x4096xf16>)
        {num_heads = 32 : i64, kv_lora_rank = 256 : i64,
         qk_nope_dim = 64 : i64, qk_rope_dim = 64 : i64, v_dim = 128 : i64,
         scale = 0.195 : f32, block_size = 128 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,      // [B, S, num_heads * (nope + rope)]
    Hip_TensorOrMemRef:$cache,      // [B, 1, T, kv_lora_rank + rope]
    Hip_TensorOrMemRef:$k_b,
    Hip_TensorOrMemRef:$v_b,
    Optional<Hip_TensorOrMemRef>:$k_b_scales,
    Optional<Hip_TensorOrMemRef>:$v_b_scales,
    Optional<Hip_TensorOrMemRef>:$k_b_zero_points,
    Optional<Hip_TensorOrMemRef>:$v_b_zero_points,
    Optional<Hip_TensorOrMemRef>:$kv_seqlen,  // [B] i64
    Hip_TensorOrMemRef:$output,     // [B, S, num_heads * v_dim]
    I64Attr:$num_heads,
    I64Attr:$kv_lora_rank,
    I64Attr:$qk_nope_dim,
    I64Attr:$qk_rope_dim,
    I64Attr:$v_dim,
    F32Attr:$scale,
    DefaultValuedAttr<I64Attr, "0">:$block_size
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `,` $cache `,` $k_b `,` $v_b `:`
        type($query) `,` type($cache) `,` type($k_b) `,` type($v_b) `)`
    (`k_b_scales` `(` $k_b_scales^ `:` type($k_b_scales) `)`)?
    (`v_b_scales` `(` $v_b_scales^ `:` type($v_b_scales) `)`)?
    (`k_b_zero_points` `(` $k_b_zero_points^ `:` type($k_b_zero_points) `)`)?
    (`v_b_zero_points` `(` $v_b_zero_points^ `:` type($v_b_zero_points) `)`)?
    (`kv_seqlen` `(` $kv_seqlen^ `:` type($kv_seqlen) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // OpStateOpInterface: the per-instance state holds the weights rearranged
  // for both evaluation orders, built from k_b/v_b on the first call (their
  // device buffers are only known then), and its GEMM descriptors.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_mla_attention", {});
    }
  }];

  let hasVerifier = 1;
}

// ===== Sparse Paged Attention (com.microsoft) ===============================

def Hip_SparsePagedAttentionOp : Hip_DpsOp_AutoReify<"sparse_paged_attention"> {
  let summary = "SparsePagedAttention, selected_only over the main cache "
                "(com.microsoft)";
  let description = [{
    com.microsoft SparsePagedAttention restricted to attention_mode =
    selected_only over the main paged KV cache. As in hip.paged_attention,
    the tokens of all requests share one axis: request b owns rows
    cumulative_sequence_length[b] .. cumulative_sequence_length[b + 1] - 1 and
    has past_seqlens[b] tokens in the cache. Each row attends to its own list
    of request-local positions instead of to every preceding position.

    Shapes, with head_size D in {128, 256}, N query heads, kvN KV heads,
    N / kvN at most 16, and all tensors f16:
      query         [T, N * D]
      key, value    [T, kvN * D]
      key_cache,
      value_cache   [num_blocks, block_size, kvN, D]
      cumulative_sequence_length  i32 [B + 1]
      past_seqlens                i32 [B]
      block_table                 i32 [B, max_blocks_per_sequence], -1 = unmapped
      selected_indices            i32 [T, max_selected]
      selected_counts             i32 [T]
      output        [T, N * D]

    The new keys and values are written to cache positions past_seqlens[b] + i
    through block_table, and `key_cache_out` / `value_cache_out` are the
    updated caches, with the buffer rules of hip.paged_attention: they should
    be the input buffers, updated in place. A distinct output first receives a
    copy of the whole input cache on every call, up to 4 GiB per cache. At
    least one request (B >= 1) is required. Row i of
    request b, at position p = past_seqlens[b] + i, attends to the first
    min(selected_counts, max_selected) entries of its selected_indices that
    lie in [0, p] and in a mapped block, with an fp32 softmax of
    scale * q . k. A row without such entries outputs zeros. A request with a
    negative past length, or whose tokens do not fit the block table, writes
    nothing and outputs zeros. All metadata is read on the device.
    `attention_metadata` is an optional host-side hint that does not change
    the result. `scale` = 0 means 1 / sqrt(head_size).
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,

    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$key,
    Hip_TensorOrMemRef:$value,
    Hip_TensorOrMemRef:$key_cache,
    Hip_TensorOrMemRef:$value_cache,
    Hip_TensorOrMemRef:$cumulative_sequence_length,
    Hip_TensorOrMemRef:$past_seqlens,
    Hip_TensorOrMemRef:$block_table,
    Hip_TensorOrMemRef:$selected_indices,
    Hip_TensorOrMemRef:$selected_counts,
    Optional<Hip_TensorOrMemRef>:$attention_metadata,

    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$key_cache_out,
    Hip_TensorOrMemRef:$value_cache_out,

    I64Attr:$num_heads,
    I64Attr:$kv_num_heads,
    DefaultValuedAttr<F32Attr, "0.0">:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query `,` $key `,` $value `,` $key_cache `,` $value_cache `,`
        $cumulative_sequence_length `,` $past_seqlens `,` $block_table `,`
        $selected_indices `,` $selected_counts
        `:`
        type($query) `,` type($key) `,` type($value) `,` type($key_cache) `,`
        type($value_cache) `,` type($cumulative_sequence_length) `,`
        type($past_seqlens) `,` type($block_table) `,`
        type($selected_indices) `,` type($selected_counts)
    `)`
    (`metadata` `(` $attention_metadata^ `:` type($attention_metadata) `)`)?
    `outs` `(`
        $output `,` $key_cache_out `,` $value_cache_out
        `:`
        type($output) `,` type($key_cache_out) `,`
        type($value_cache_out)
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

// ===== Attention over a key/value buffer =====================================

def Hip_GqaCachedOp : Hip_DpsOp_AutoReifyInfer<"gqa_cached", "Output",
    [OpStateOpInterface]> {
  let summary = "Causal attention over a key/value buffer";
  let description = [{
    Causal scaled dot-product attention of `query` [B, S, num_heads * dk]
    over `key` [B, kv_num_heads, T, dk] and `value` [B, kv_num_heads, T, dv]
    (BNSH). Query head h reads key/value head h / (num_heads / kv_num_heads).
    The op only reads key and value.

    Without `kv_seqlen` all T rows are valid. With `kv_seqlen` ([B] int64)
    the first Tv = kv_seqlen[b] rows of batch b are valid and the remaining
    rows are not read; S <= Tv <= T. Query row i attends to rows
    0 .. Tv - S + i, so the queries are the last S of the Tv valid positions.
    A length outside [S, T] fails the run through the session's device error
    flag; the attention then reads the length clamped into that range, so it
    never reads past the buffer.
    This is ONNX Attention with is_causal = 1 and nonpad_kv_seqlen.

    The verifier compares dims that are static on both sides; the lowering
    compares the others at runtime, and a mismatch fails the run.

    Result per head: softmax(scale * Q_h K_h^T + causal mask) V_h.

    Example:
    ```mlir
    hip.gqa_cached(%ctx) ins(%q, %k, %v : tensor<1x?x4096xf16>,
        tensor<1x8x?x128xf16>, tensor<1x8x?x128xf16>)
        kv_seqlen(%len : tensor<1xi64>)
        outs(%out : tensor<1x?x4096xf16>)
        {num_heads = 32 : i64, kv_num_heads = 8 : i64, scale = 0.088 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,              // [B, S, num_heads * dk]
    Hip_TensorOrMemRef:$key,                // [B, kv_num_heads, T, dk]
    Hip_TensorOrMemRef:$value,              // [B, kv_num_heads, T, dv]
    Optional<Hip_TensorOrMemRef>:$kv_seqlen, // [B] i64
    Hip_TensorOrMemRef:$output,             // [B, S, num_heads * dv]
    I64Attr:$num_heads,
    I64Attr:$kv_num_heads,
    F32Attr:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `,` $key `,` $value `:`
        type($query) `,` type($key) `,` type($value) `)`
    (`kv_seqlen` `(` $kv_seqlen^ `:` type($kv_seqlen) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // OpStateOpInterface: a GqaState, whose GEMM descriptor cache serves the
  // decomposed path taken where no fused kernel applies.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_gqa", {});
    }
  }];

  let hasVerifier = 1;
}

// ===== rocMLIR Elementwise Groups ============================================

def Hip_YieldOp : Hip_Op<"yield", [Pure, Terminator,
    ParentOneOf<["RocMlirElementwiseOp", "RocMlirAttentionOp"]>]> {
  let summary = "Yield results from an outline region";
  let description = [{
    Terminates the body of a `hip.rocmlir_elementwise` or a
    `hip.rocmlir_attention` operation, forwarding the computed results back to
    the parent op.

    Example:
    ```mlir
    hip.yield %result : tensor<1x1x8x8xf32>
    ```
  }];

  let arguments = (ins Variadic<AnyRankedTensor>:$values);

  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, ::mlir::ValueRange{});
    }]>
  ];

  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

def Hip_RocMlirElementwiseOp : Hip_Op<"rocmlir_elementwise", [
    SingleBlockImplicitTerminator<"YieldOp">,
    IsolatedFromAbove,
    RecursiveMemoryEffects
]> {
  let summary = "A group of pointwise ops for one rocMLIR kernel";
  let description = [{
    Groups pointwise ops, transposes, static reshapes and quantize ops of
    main_graph that hip-fuse-rocmlir-elementwise selected for one rocMLIR
    kernel. hip-fuse-rocmlir-anchor then takes the group into the epilogue
    or prologue of an anchor kernel, or inlines it back. No op of this kind
    survives the rocMLIR fusion.

    The block arguments are the context, then the inputs. The body holds
    the grouped ops and the tensor.empty inits they write. Every input and
    result has a static shape and no integer wider than 32 bits; a result
    is never rank 0.

    Example:
    ```mlir
    %r = hip.rocmlir_elementwise(%ctx)
        ins(%x, %b : tensor<1x64x56x56xf16>, tensor<1x64x1x1xf16>)
        -> tensor<1x64x56x56xf16> {
    ^bb0(%c: !hip.context, %a0: tensor<1x64x56x56xf16>,
         %a1: tensor<1x64x1x1xf16>):
      %e = tensor.empty() : tensor<1x64x56x56xf16>
      %s = hip.add(%c) ins(%a0, %a1 : tensor<1x64x56x56xf16>,
                                     tensor<1x64x1x1xf16>)
          outs(%e : tensor<1x64x56x56xf16>) -> tensor<1x64x56x56xf16>
      hip.yield %s : tensor<1x64x56x56xf16>
    }
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Variadic<AnyRankedTensor>:$inputs);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    `(` $ctx `)` (`ins` `(` $inputs^ `:` type($inputs) `)`)? `->`
    type($results) $body attr-dict
  }];
  let hasVerifier = 1;
}

// ===== rocMLIR Attention Regions =============================================

def Hip_RocMlirAttentionOp : Hip_Op<"rocmlir_attention", [
    SingleBlockImplicitTerminator<"YieldOp">,
    IsolatedFromAbove,
    RecursiveMemoryEffects
]> {
  let summary = "The ops of one attention, kept for one rocMLIR kernel";
  let description = [{
    Holds an attention that reached the compiler as separate ops: the product
    of the queries and the keys, the ops on the scores, the softmax over the
    keys and the product with the values. hip-fuse-rocmlir-attention wraps
    the ops, unchanged and in their order, when `describeAttention` reads them
    as one attention that a rocMLIR kernel takes. hip-fuse-rocmlir-anchor then
    outlines the op as an attention anchor, or puts its body back
    (hip-inline-rocmlir-attention does the same). No op of this kind survives
    the rocMLIR fusion, and none has a lowering of its own.

    The block arguments are the context, then the inputs: Q, K, V and the
    tensors the scores read. The one result is the result of the second
    product. Constants the description reads (a scale, a mask fill value, a
    causal mask) are in the body.

    Example:
    ```mlir
    %y = hip.rocmlir_attention(%ctx)
        ins(%q, %k, %v : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>,
                         tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
    ^bb0(%c: !hip.context, %a0: tensor<2x4x16x8xf16>,
         %a1: tensor<2x4x8x16xf16>, %a2: tensor<2x4x16x8xf16>):
      %e0 = tensor.empty() : tensor<2x4x16x16xf16>
      %s = hip.matmul(%c) ins(%a0, %a1 : tensor<2x4x16x8xf16>,
                                         tensor<2x4x8x16xf16>)
          outs(%e0 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
      %e1 = tensor.empty() : tensor<2x4x16x16xf16>
      %p = hip.miopen.softmax(%c) ins(%s : tensor<2x4x16x16xf16>)
          outs(%e1 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
      %e2 = tensor.empty() : tensor<2x4x16x8xf16>
      %r = hip.matmul(%c) ins(%p, %a2 : tensor<2x4x16x16xf16>,
                                         tensor<2x4x16x8xf16>)
          outs(%e2 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
      hip.yield %r : tensor<2x4x16x8xf16>
    }
    ```
  }];

  let arguments = (ins Hip_ContextType:$ctx, Variadic<AnyRankedTensor>:$inputs);
  let results = (outs AnyRankedTensor:$result);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    `(` $ctx `)` (`ins` `(` $inputs^ `:` type($inputs) `)`)? `->`
    type($result) $body attr-dict
  }];
  let hasVerifier = 1;
}

// ===== Multi-Head Attention =================================================

def Hip_MultiHeadAttentionOp : Hip_DpsOp_AutoReify<"multi_head_attention", [AttrSizedOperandSegments, OpStateOpInterface]> {
  let summary = "Multi-Head Attention (com.microsoft.MultiHeadAttention v1)";
  let description = [{
    Implements the com.microsoft.MultiHeadAttention operator (opset v1).

    Multi-Head Self/Cross Attention with optional bias from input projection.
    Supports packed QKV in `query`, packed KV in `key`, separate Q/K/V,
    optional key padding mask, optional additive attention bias, KV cache
    (past_key/past_value) with optional buffer-sharing
    (past_sequence_length), unidirectional (causal) masking, and an optional
    cache_indirection buffer for beam-search decoding.

    Inputs (1-10, MS spec order):
      1. query                 (required, T) - either:
                                  * (batch, seq_q, hidden)         standard
                                  * (batch, seq_kv, num_heads, 3, head_size)
                                                                   packed QKV
      2. key                   (optional, T) - either:
                                  * (batch, seq_kv, hidden)
                                  * (batch, seq_kv, num_heads, 2, head_size)
                                                                   packed KV
                                  * (batch, num_heads, seq_kv, head_size)
                                                                   past_key
      3. value                 (optional, T) - (batch, seq_kv, v_hidden) or
                                                past_value layout
      4. bias                  (optional, T) - 1-D (hidden + hidden + v_hidden)
      5. key_padding_mask      (optional, M) - 1-D / 2-D / 3-D mask
      6. attention_bias        (optional, T) - bias added to QxK'
      7. past_key              (optional, T) - past KV cache for key
      8. past_value            (optional, T) - past KV cache for value
      9. past_sequence_length  (optional, M) - used with buffer sharing
     10. cache_indirection     (optional, M) - beam-search cache routing

    Optional id mask (not in the MS spec; produced by the vision attention
    fusion from a frame-masked softmax):
      row_ids, col_ids (i64, rank 1, both or neither) - query q keeps key k
          only when row_ids[q] == col_ids[k]; each vector is as long as the
          axis it indexes, or 1 to broadcast. Printed as
          `ids(%row_ids, %col_ids : type, type)` after `ins(...)`.

    DPS output buffers (1-4):
      output         (required, T) - (batch, seq_q, v_hidden)
      present_key    (optional, T) - present KV cache for key
      present_value  (optional, T) - present KV cache for value
      qk             (optional, QK) - debug QK matrix

    Attributes:
      num_heads          (required) - number of attention heads
      mask_filter_value  (optional, default -10000.0) - value to fill masked
                                                       positions
      scale              (optional, default 0.0) - 0.0 means
                                                  1/sqrt(head_size) at runtime
      unidirectional     (optional, default 0) - 1 = causal mask

    Example (basic self-attention with separate Q/K/V):
    ```mlir
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x128x4096xf16, 1>, memref<1x128x4096xf16, 1>,
            memref<1x128x4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {num_heads = 32 : i64, scale = 0.0 : f32,
         mask_filter_value = -1.000000e+04 : f32, unidirectional = 0 : i64}
    ```
  }];

  let arguments = (ins
    // Internal context (HIP-specific, not ONNX spec)
    Hip_ContextType:$ctx,

    // === MS MultiHeadAttention spec inputs 1-10 ===

    // Input 1: query (required)
    Hip_TensorOrMemRef:$query,

    // Inputs 2-3: key/value (optional - packed QKV in query when both absent)
    Optional<Hip_TensorOrMemRef>:$key,
    Optional<Hip_TensorOrMemRef>:$value,

    // Input 4: bias (optional - input-projection bias)
    Optional<Hip_TensorOrMemRef>:$bias,

    // Input 5: key_padding_mask (optional)
    Optional<Hip_TensorOrMemRef>:$key_padding_mask,

    // Input 6: attention_bias (optional - added to Q*K')
    Optional<Hip_TensorOrMemRef>:$attention_bias,

    // Inputs 7-8: past_key / past_value (optional - KV cache)
    Optional<Hip_TensorOrMemRef>:$past_key,
    Optional<Hip_TensorOrMemRef>:$past_value,

    // Input 9: past_sequence_length (optional - used with buffer sharing)
    Optional<Hip_TensorOrMemRef>:$past_sequence_length,

    // Input 10: cache_indirection (optional - beam-search cache routing)
    Optional<Hip_TensorOrMemRef>:$cache_indirection,

    // Optional id mask (both or neither)
    Optional<Hip_TensorOrMemRef>:$row_ids,
    Optional<Hip_TensorOrMemRef>:$col_ids,

    // === DPS output buffers (1-4) ===
    Hip_TensorOrMemRef:$output,
    Optional<Hip_TensorOrMemRef>:$present_key,
    Optional<Hip_TensorOrMemRef>:$present_value,
    Optional<Hip_TensorOrMemRef>:$qk,

    // === Attributes ===
    I64Attr:$num_heads,
    DefaultValuedAttr<F32Attr, "-1.000000e+04">:$mask_filter_value,
    DefaultValuedAttr<F32Attr, "0.0">:$scale,
    DefaultValuedAttr<I64Attr, "0">:$unidirectional
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query
        ( `,` $key^ )?
        ( `,` $value^ )?
        ( `,` $bias^ )?
        ( `,` $key_padding_mask^ )?
        ( `,` $attention_bias^ )?
        ( `,` $past_key^ )?
        ( `,` $past_value^ )?
        ( `,` $past_sequence_length^ )?
        ( `,` $cache_indirection^ )?
        `:`
        type($query)
        ( `,` type($key)^ )?
        ( `,` type($value)^ )?
        ( `,` type($bias)^ )?
        ( `,` type($key_padding_mask)^ )?
        ( `,` type($attention_bias)^ )?
        ( `,` type($past_key)^ )?
        ( `,` type($past_value)^ )?
        ( `,` type($past_sequence_length)^ )?
        ( `,` type($cache_indirection)^ )?
    `)`
    ( `ids` `(` $row_ids^ `,` $col_ids `:` type($row_ids) `,` type($col_ids)
      `)` )?
    `outs` `(`
        $output
        ( `,` $present_key^ )?
        ( `,` $present_value^ )?
        ( `,` $qk^ )?
        `:`
        type($output)
        ( `,` type($present_key)^ )?
        ( `,` type($present_value)^ )?
        ( `,` type($qk)^ )?
    `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;

  // OpStateOpInterface: construct this MHA instance's per-session hipBLASLt
  // GEMM descriptor/algo cache (MhaState). No compile-time params — the cache
  // fills lazily per GEMM shape. The construct fn stores the state into
  // op_states[slot] itself.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot,
          "hipdnn_ep_op_state_construct_multi_head_attention", {});
    }
  }];
}

def Hip_LinearAttentionOp : Hip_DpsOp_AutoReify<"linear_attention", [AttrSizedOperandSegments]> {
  let summary = "Linear attention with recurrent state (com.microsoft.LinearAttention)";
  let description = [{
    Unified linear attention operator for autoregressive decoding (T=1) and
    prefill (T>1).

    All inputs use 3D packed format [B, T, H*D]; q_num_heads and kv_num_heads
    are always required. The op internally unpacks to 4D for computation.

    The update_rule attribute selects the recurrence type:
      "linear":       S_t = S_{t-1} + k_t (x) v_t
      "gated":        S_t = exp(g_t) * S_{t-1} + k_t (x) v_t
      "delta":        S_t = S_{t-1} + b_t * k_t (x) (v_t - S_{t-1}^T k_t)
      "gated_delta":  S_t = exp(g_t) * S_{t-1} + b_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T k_t)

    Head counts are three-way (subject to divisibility constraints):
      - H_q   = q_num_heads             (query heads, attribute)
      - H_kv  = kv_num_heads            (KV state heads, attribute)
      - n_k   = key.shape[-1] / d_k     (key heads, derived at runtime)
    Constraints:
      - n_k divides H_kv  (multiple KV heads may share one K head when n_k<H_kv)
      - Either H_q % H_kv == 0  (standard GQA, H_q >= H_kv)
        or     H_kv % H_q == 0  (inverse GQA,   H_q <  H_kv)

    Output head count H_o = max(H_q, H_kv):
      - Standard GQA (H_q >= H_kv): output packed in Q-head order.
      - Inverse GQA  (H_q <  H_kv): output packed in KV-head order, i.e. each
        KV state produces its own output slot.

    Inputs (3-6):
      1. query       (required, T) - [B, T, H_q * d_k]
      2. key         (required, T) - [B, T, n_k * d_k], n_k | H_kv
      3. value       (required, T) - [B, T, H_kv * d_v]
      4. past_state  (optional, S) - [B, H_kv, d_k, d_v]
      5. decay       (optional, T) - [B, T, H_kv * d_k] or [B, T, H_kv]
      6. beta        (optional, T) - [B, T, H_kv] or [B, T, 1]

    DPS output buffers:
      output        (required, T) - [B, T, max(H_q, H_kv) * d_v]
      present_state (required, S) - [B, H_kv, d_k, d_v]

    Gate prologue (optional, folded from the elementwise ops that usually
    produce decay and beta):
      decay_bias, decay_scale - [H_kv] f32, present together. decay is then
        the raw per-head projection [B, T, H_kv] in the per-token element
        type, and the log-decay is
        g = decay_scale[h] * softplus(f32(decay) + decay_bias[h]).
        Requires an f32 state.
      beta_sigmoid - beta is the raw projection; the op reads
        sigmoid(beta) rounded to beta's element type.

    Example:
    ```mlir
    hip.linear_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x1x4096xf16, 1>, memref<1x1x1024xf16, 1>,
            memref<1x1x1024xf16, 1>)
        past_state(%past : memref<1x8x128x128xf16, 1>)
        decay(%g : memref<1x1x1024xf16, 1>)
        beta(%b : memref<1x1x8xf16, 1>)
        outs(%output, %state : memref<1x1x4096xf16, 1>,
                                memref<1x8x128x128xf16, 1>)
        {q_num_heads = 32 : i64, kv_num_heads = 8 : i64,
         scale = 0.0 : f32, update_rule = "gated_delta"}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,

    // Required inputs (spec order 1-3)
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$key,
    Hip_TensorOrMemRef:$value,

    // Optional inputs (spec order 4-6)
    Optional<Hip_TensorOrMemRef>:$past_state,
    Optional<Hip_TensorOrMemRef>:$decay,
    Optional<Hip_TensorOrMemRef>:$beta,
    Optional<Hip_TensorOrMemRef>:$decay_bias,
    Optional<Hip_TensorOrMemRef>:$decay_scale,

    // DPS output buffers
    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$present_state,

    // Required attributes
    I64Attr:$q_num_heads,
    I64Attr:$kv_num_heads,

    // Optional attributes (with defaults)
    DefaultValuedAttr<F32Attr, "0.0">:$scale,
    DefaultValuedAttr<I64Attr, "0">:$chunk_size,
    DefaultValuedAttr<StrAttr, "\"gated_delta\"">:$update_rule,
    UnitAttr:$beta_sigmoid
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query `,` $key `,` $value `:`
        type($query) `,` type($key) `,` type($value)
    `)`
    (`past_state` `(` $past_state^ `:` type($past_state) `)`)?
    (`decay` `(` $decay^ `:` type($decay) `)`)?
    (`beta` `(` $beta^ `:` type($beta) `)`)?
    (`decay_bias` `(` $decay_bias^ `:` type($decay_bias) `)`)?
    (`decay_scale` `(` $decay_scale^ `:` type($decay_scale) `)`)?
    `outs` `(` $output `,` $present_state `:`
              type($output) `,` type($present_state) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_GatedDeltaNetOp : Hip_DpsOp_AutoReify<"gated_delta_net"> {
  let summary = "Gated delta rule recurrence (com.microsoft GatedDeltaNet)";
  let description = [{
    com.microsoft GatedDeltaNet restricted to packed QKV,
    update_rule = gated_delta, gate_activation = qwen,
    beta_activation = sigmoid and qk_l2_norm = 1.

    Shapes, with Hv, dv, dk taken from the state and
    Hqk = (P - Hv*dv) / (2*dk):
      qkv           [B, L, P]          T = f16 or f32, row = [q | k | v]
                                       with Hqk*dk, Hqk*dk, Hv*dv elements
      decay, beta   [B, L, Hv]         f32 or f16, both the same
      initial_state [B, Hv, dv, dk]    f32, V-major
      a_log, dt_bias [Hv]              f32
      output        [B, L, Hv, dv]     T
      final_state   [B, Hv, dv, dk]    f32

    Hv must be a multiple of Hqk and dk one of 32, 64, 128, 256. For each
    token and value head hv, with hq = hv * Hqk / Hv:
      q, k  = heads hq of the q and k segments, each scaled by
              rsqrt(sum(x^2) + 1e-12)
      g     = -exp(a_log[hv]) * softplus(decay + dt_bias[hv])
      b     = sigmoid(beta)
      S     = exp(g) * S
      delta = b * (v - S^T k)
      S     = S + k (x) delta
      o     = scale * S^T q
    `scale` = 0 means 1 / sqrt(dk).

    f16 decay and beta are widened to f32 on load, which is exact. As memrefs
    they may be views of a wider buffer, e.g. the halves of one [B, L, 2*Hv]
    projection: the lowering passes each view's first element and their
    shared token stride.

    With cumulative_sequence_length (i32 [B + 1], the exclusive prefix sums of
    the per-request token counts) the requests are packed along a single token
    axis instead of the [B, L] pair: qkv is [T, P], decay and beta are
    [T, Hv] and output is [T, Hv, dv]. Request b owns tokens
    [cu[b], cu[b+1]) and starts from its own slice of initial_state; a request
    with no tokens passes its state through unchanged. B is then the first
    dim of initial_state.

    Example:
    ```mlir
    hip.gated_delta_net(%ctx)
        ins(%qkv, %decay, %beta, %state, %a_log, %dt_bias :
            memref<1x1x10240xf16, 1>, memref<1x1x48xf32, 1>,
            memref<1x1x48xf32, 1>, memref<1x48x128x128xf32, 1>,
            memref<48xf32, 1>, memref<48xf32, 1>)
        outs(%out, %final : memref<1x1x48x128xf16, 1>,
                            memref<1x48x128x128xf32, 1>)
        {scale = 0.0 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$qkv,
    Hip_TensorOrMemRef:$decay,
    Hip_TensorOrMemRef:$beta,
    Optional<Hip_TensorOrMemRef>:$cumulative_sequence_length,
    Hip_TensorOrMemRef:$initial_state,
    Hip_TensorOrMemRef:$a_log,
    Hip_TensorOrMemRef:$dt_bias,
    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$final_state,
    DefaultValuedAttr<F32Attr, "0.0">:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $qkv `,` $decay `,` $beta `,` $initial_state `,` $a_log `,` $dt_bias
        `:` type($qkv) `,` type($decay) `,` type($beta) `,`
        type($initial_state) `,` type($a_log) `,` type($dt_bias)
    `)`
    (`cu` `(` $cumulative_sequence_length^ `:`
              type($cumulative_sequence_length) `)`)?
    `outs` `(` $output `,` $final_state `:`
              type($output) `,` type($final_state) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def Hip_DynamicSparseAttentionOp : Hip_DpsOp_AutoReify<"dynamic_sparse_attention",
    [AttrSizedOperandSegments]> {
  let summary = "Attention over per-row selected KV positions "
                "(com.microsoft DynamicSparseAttention)";
  let description = [{
    com.microsoft DynamicSparseAttention restricted to
    attention_mode = selected_only, selected_kv_source = main, is_causal = 1,
    a past cache, and no ORT rotary or q/k norm inputs, local window or head
    sink.

    Shapes, with N = num_heads, kvN = kv_num_heads, D = head size:
      query                   [B, S, N*D]          f16
                              [B, S, (N+2*kvN)*D]  packed, without key/value
      key, value (optional)   [B, S, kvN*D]        f16
      past_key, past_value    [B, kvN, Cap, D]     f16
      selected_indices        [B*S, K]             i32
      selected_counts         [B*S]                i32
      seqlens_k               [B]                  i32
      gate (optional)         [B, S, N*D]          f16
      q/k_norm_weight (opt.)  [D]                  f16
      position_ids (opt.)     [3, B, S]            i64
      cos/sin_cache (opt.)    [Y, R/2]             f16
      output                  [B, S, N*D]          f16
      present_key/value       [B, kvN, Cap, D]     f16

    key and value are both given, or both absent with query holding each
    token's q, k and v heads in that order. D must be 128 or 256 and N / kvN
    at most 16; scale must be finite and non-negative. Dynamic dims, including
    the cache head dim, are checked against these shapes at run time. present
    starts as past (they may share a buffer). With T = seqlens_k[b] + 1, token
    s of batch b is written to cache position T - S + s when that lies in
    [0, Cap). Row (b, s) attends from position T - S + s if S <= T <= Cap and
    has no candidates otherwise. Its candidates are the first
    clamp(selected_counts, 0, K) entries of selected_indices, keeping only
    0 <= idx <= T - S + s; duplicates count each time. Head h uses KV head
    h / (N / kvN). Logits are scale * q.k in fp32 and an empty candidate set
    gives a zero output.

    The prologue operands q_norm_weight, k_norm_weight, position_ids,
    cos_cache and sin_cache come together with norm_epsilon, mrope_section
    (three entries, R = 2 * their sum <= D) and mrope_layout (0 or 1). Each
    query and key head (including the keys written to present_key) is then
    first RMS-normalized, x * rsqrt(mean(x^2) + norm_epsilon) * weight in fp32
    rounded to f16, and its first R channels rotated by split-half MRoPE,
    rounded to f16: the result of a SimplifiedLayerNormalization over each
    head followed by MRotaryEmbedding (interleaved = 0). Frequency j < R / 2
    reads its position from row 0, 1 or 2 of position_ids, the MRoPE section
    that mrope_section and mrope_layout give it; a position outside [0, Y)
    leaves the pair unrotated.

    With gate, output = attention * Sigmoid(gate), rounded to f16 after the
    attention, after the sigmoid and after the product.

    past_sequence_length (optional, i32 [1]) pairs the op with a pair_format
    hip.sparse_attention_indexer of that past length P, whose selection it
    reads: row (b, s) with P + s + 1 <= K is dense, and its c-th candidate
    is position c (for c below its count) instead of a selected_indices
    entry, which the indexer left unwritten there. The other filters are
    unchanged.

    Example:
    ```mlir
    hip.dynamic_sparse_attention(%ctx) ins(%q : memref<1x1x6144xf16, 1>)
        kv(%k, %v : memref<1x1x512xf16, 1>, memref<1x1x512xf16, 1>)
        cache(%past_k, %past_v : memref<1x2x4096x256xf16, 1>,
              memref<1x2x4096x256xf16, 1>)
        select(%idx, %cnt, %seqlens : memref<1x2051xi32, 1>,
               memref<1xi32, 1>, memref<1xi32, 1>)
        gate(%g : memref<1x1x6144xf16, 1>)
        outs(%out, %present_k, %present_v : memref<1x1x6144xf16, 1>,
             memref<1x2x4096x256xf16, 1>, memref<1x2x4096x256xf16, 1>)
        {num_heads = 24 : i64, kv_num_heads = 2 : i64, scale = 6.250000e-02 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Optional<Hip_TensorOrMemRef>:$key,
    Optional<Hip_TensorOrMemRef>:$value,
    Hip_TensorOrMemRef:$past_key,
    Hip_TensorOrMemRef:$past_value,
    Hip_TensorOrMemRef:$selected_indices,
    Hip_TensorOrMemRef:$selected_counts,
    Hip_TensorOrMemRef:$seqlens_k,
    Optional<Hip_TensorOrMemRef>:$gate,
    Optional<Hip_TensorOrMemRef>:$q_norm_weight,
    Optional<Hip_TensorOrMemRef>:$k_norm_weight,
    Optional<Hip_TensorOrMemRef>:$position_ids,
    Optional<Hip_TensorOrMemRef>:$cos_cache,
    Optional<Hip_TensorOrMemRef>:$sin_cache,
    Optional<Hip_TensorOrMemRef>:$past_sequence_length,
    Hip_TensorOrMemRef:$output,
    Hip_TensorOrMemRef:$present_key,
    Hip_TensorOrMemRef:$present_value,
    I64Attr:$num_heads,
    I64Attr:$kv_num_heads,
    F32Attr:$scale,
    OptionalAttr<F32Attr>:$norm_epsilon,
    OptionalAttr<DenseI64ArrayAttr>:$mrope_section,
    OptionalAttr<I64Attr>:$mrope_layout
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `:` type($query) `)`
    (`kv` `(` $key^ `,` $value `:` type($key) `,` type($value) `)`)?
    `cache` `(` $past_key `,` $past_value `:` type($past_key) `,`
        type($past_value) `)`
    `select` `(` $selected_indices `,` $selected_counts `,` $seqlens_k `:`
        type($selected_indices) `,` type($selected_counts) `,`
        type($seqlens_k) `)`
    (`gate` `(` $gate^ `:` type($gate) `)`)?
    (`prologue` `(` $q_norm_weight^ `,` $k_norm_weight `,` $position_ids `,`
        $cos_cache `,` $sin_cache `:` type($q_norm_weight) `,`
        type($k_norm_weight) `,` type($position_ids) `,` type($cos_cache) `,`
        type($sin_cache) `)`)?
    (`pair` `(` $past_sequence_length^ `:` type($past_sequence_length) `)`)?
    `outs` `(` $output `,` $present_key `,` $present_value `:`
              type($output) `,` type($present_key) `,` type($present_value) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_SparseAttentionIndexerOp : Hip_DpsOp_AutoReify<"sparse_attention_indexer",
    [AttrSizedOperandSegments]> {
  let summary = "Query-aware selection of KV token blocks "
                "(com.microsoft SparseAttentionIndexer, policy_mode = qsa)";
  let description = [{
    com.microsoft SparseAttentionIndexer restricted to policy_mode = qsa with
    packed QK (no separate key). present_key holds the P valid past_key rows
    with the new keys appended.

    Shapes, with N query heads (at most 8), D = 128, R the rotary width
    (even, <= D),
    X rotary rows, P past length, T = P + S, r = compress_ratio,
    K = token_budget / r (at most 512):
      query               [B, S, (N + 1) * D]   f16 or f32; key = last D
      query/key_norm_weight [D]
      cos/sin_cache       [X, R] or [B, X, R]; [Y, R / 2] with
                          rotary_position_ids
      mask (optional)     [B, T]                i64, nonzero = visible
      past_key            [B, P, D]
      past_sequence_length (optional) [1]       i32
      rotary_position_ids (optional) [M, B, X]  i64
      selected_indices    [B, S, K * r + r - 1] i32
      present_key         [B, T, D]
      selected_counts (optional) [B, S]         i32
    With past_sequence_length, P is its value and past_key / present_key
    are both [B, C, D] with T <= C. They may alias, in which case only rows
    P .. T - 1 of present_key are written.
    The last dims of past_key, present_key and selected_indices must be
    static, epsilon finite and non-negative. Dynamic dims are checked against
    these shapes at run time.

    Row (b, s) sees visible = ascending t <= P + s with mask[b, t] != 0.
    Block j is visible[r*j .. r*j + r - 1] for j < len(visible) / r. Its key
    is the fp32 mean of those present_key rows, RMS-normalized
    (x * rsqrt(mean(x^2) + epsilon) * key_norm_weight) and rotated by the
    split-half RoPE on the first R channels at cos/sin row
    clamp(visible[r*j], 0, X - 1). Each query head is normalized with
    query_norm_weight and rotated at row clamp(P + s, 0, X - 1). The score is
    scale * sum_h max(0, q_h . k_j) in fp32. The top min(K, blocks) blocks,
    ordered by score descending then block index ascending, emit their r
    token indices; the remaining visible tail follows and -1 fills the rest.
    selected_counts, when given, receives the number of non-negative entries
    of each selected_indices row.

    With rotary_position_ids [M, B, X] (i64), cos/sin_cache are base tables
    [Y, R / 2] and rotary_sections (R / 2 entries in [0, M)) gives the MRoPE
    section of each frequency, the row of the ids that holds its positions:
    channel d of row t in batch b uses base row
    ids[rotary_sections[d mod R / 2], b, t], wrapped once if negative and
    clamped to [0, Y - 1]. This is the [B, X, R] MRoPE table a
    Gather/Where/Concat subgraph would otherwise materialize, read only at the
    rows the indexer rotates.

    pair_format, which needs past_sequence_length and selected_counts and no
    mask, marks a selection read only by hip.dynamic_sparse_attention ops
    paired through the same past_sequence_length. Row (b, s) with
    P + s + 1 <= K * r + r - 1 selects every position; its selected_indices
    row is left unwritten (its count is still written). The other rows list
    their top blocks by ascending block index rather than by score.

    Example:
    ```mlir
    hip.sparse_attention_indexer(%ctx)
        ins(%q, %qw, %kw, %cos, %sin, %past :
            memref<1x1x640xf16, 1>, memref<128xf16, 1>, memref<128xf16, 1>,
            memref<1x?x64xf16, 1>, memref<1x?x64xf16, 1>,
            memref<1x?x128xf16, 1>)
        mask(%mask : memref<1x?xi64, 1>)
        outs(%sel, %present : memref<1x1x2051xi32, 1>, memref<1x?x128xf16, 1>)
        {compress_ratio = 4 : i64, token_budget = 2048 : i64,
         epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$query_norm_weight,
    Hip_TensorOrMemRef:$key_norm_weight,
    Hip_TensorOrMemRef:$cos_cache,
    Hip_TensorOrMemRef:$sin_cache,
    Hip_TensorOrMemRef:$past_key,
    Optional<Hip_TensorOrMemRef>:$mask,
    Optional<Hip_TensorOrMemRef>:$past_sequence_length,
    Optional<Hip_TensorOrMemRef>:$rotary_position_ids,
    Hip_TensorOrMemRef:$selected_indices,
    Hip_TensorOrMemRef:$present_key,
    Optional<Hip_TensorOrMemRef>:$selected_counts,
    I64Attr:$compress_ratio,
    I64Attr:$token_budget,
    F32Attr:$epsilon,
    F32Attr:$scale,
    OptionalAttr<DenseI32ArrayAttr>:$rotary_sections,
    UnitAttr:$pair_format
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query `,` $query_norm_weight `,` $key_norm_weight `,` $cos_cache `,`
        $sin_cache `,` $past_key
        `:` type($query) `,` type($query_norm_weight) `,`
        type($key_norm_weight) `,` type($cos_cache) `,` type($sin_cache) `,`
        type($past_key)
    `)`
    (`mask` `(` $mask^ `:` type($mask) `)`)?
    (`past_sequence_length` `(` $past_sequence_length^ `:`
        type($past_sequence_length) `)`)?
    (`rotary_position_ids` `(` $rotary_position_ids^ `:`
        type($rotary_position_ids) `)`)?
    `outs` `(` $selected_indices `,` $present_key `:`
              type($selected_indices) `,` type($present_key) `)`
    (`counts` `(` $selected_counts^ `:` type($selected_counts) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_PackedSparseAttentionIndexerOp
    : Hip_DpsOp_AutoReify<"packed_sparse_attention_indexer"> {
  let summary = "Packed, variable-length query-aware selection of KV token "
                "blocks (com.microsoft PackedSparseAttentionIndexer, "
                "policy_mode = qsa)";
  let description = [{
    com.microsoft PackedSparseAttentionIndexer restricted to policy_mode = qsa.
    Every request's tokens are flattened into one [T, ...] axis, request b
    owning rows cumulative_sequence_lengths[b] .. cumulative_sequence_lengths
    [b + 1] - 1. Unlike hip.sparse_attention_indexer, the per-request state is
    a fixed-capacity cache of already prepared (pooled, normalized, rotated)
    block keys plus the raw keys of the trailing incomplete block, updated in
    place of re-pooling the whole key history on every call.

    Shapes, with B requests, T packed tokens, N query heads (at most 8),
    D = 128, R the rotary width (even, <= D), X rotary rows, C the state
    capacity, r = compress_ratio, K = token_budget / r:
      query               [T, N * D]            f16 or f32; with no key operand
                                                [T, (N + 1) * D] and key = last D
      key (optional)      [T, D]
      query/key_norm_weight [D]
      cos/sin_cache       [X, R] or [B, X, R]
      cumulative_sequence_lengths [B + 1]       i32, device resident
      past_sequence_lengths [B]                 i32, device resident
      past_key_state      [B, C, D]             prepared block keys
      past_kv_buffer      [B, 2 * r - 1, D]     raw keys of the incomplete block
      past_state_lengths  [B, 2]                i32: complete blocks, pending
      selected_indices    [T, K * r + r - 1]    i32
      selected_counts     [T]                   i32
      present_key_state / present_kv_buffer / present_state_lengths
                          the shapes of their past_ counterparts

    A request with p = past_sequence_lengths[b] and a valid state satisfies
    p = r * past_state_lengths[b, 0] + past_state_lengths[b, 1]. Its n new raw
    keys extend the pending ones; every completed group of r is fp32 mean
    pooled, RMS-normalized with key_norm_weight, split-half rotated on the
    first R channels at the group's first position and rounded once into the
    next present_key_state row. The unfinished tail becomes present_kv_buffer.
    Query row i of the request sits at position p + i, is RMS-normalized with
    query_norm_weight and rotated at cos/sin row clamp(p + i, 0, X - 1). Its
    score for block j < (p + i + 1) / r is scale * sum_h max(0, q_h . k_j) in
    fp32. The top min(K, blocks) blocks, ordered by score descending then
    block index ascending, emit their r request-local token indices; the
    remaining visible tail follows and -1 fills the rest. selected_counts is
    the number of non-negative entries of the row.

    A request whose metadata is inconsistent (state lengths that do not match
    past_sequence_lengths, or more blocks than C) keeps its state, clamps its
    state lengths and emits an empty selection.

    past_* and present_* may alias; otherwise the valid prefix of the state is
    copied. At least one request (B >= 1) is required; a step without tokens
    (T = 0) is allowed. All metadata is read by the kernels on the device, so
    the op needs no host synchronization.

    Example:
    ```mlir
    hip.packed_sparse_attention_indexer(%ctx)
        ins(%q, %qw, %kw, %cos, %sin, %cu, %past, %state, %buf, %lens :
            memref<?x512xf16, 1>, memref<128xf16, 1>,
            memref<128xf16, 1>, memref<?x?x64xf16, 1>, memref<?x?x64xf16, 1>,
            memref<?xi32, 1>, memref<?xi32, 1>, memref<?x262144x128xf16, 1>,
            memref<?x7x128xf16, 1>, memref<?x2xi32, 1>)
        key(%k : memref<?x128xf16, 1>)
        outs(%sel, %counts, %pstate, %pbuf, %plens :
            memref<?x2051xi32, 1>, memref<?xi32, 1>,
            memref<?x262144x128xf16, 1>, memref<?x7x128xf16, 1>,
            memref<?x2xi32, 1>)
        {compress_ratio = 4 : i64, token_budget = 2048 : i64,
         epsilon = 9.99999997E-7 : f32, scale = 0.0883883461 : f32}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Optional<Hip_TensorOrMemRef>:$key,
    Hip_TensorOrMemRef:$query_norm_weight,
    Hip_TensorOrMemRef:$key_norm_weight,
    Hip_TensorOrMemRef:$cos_cache,
    Hip_TensorOrMemRef:$sin_cache,
    Hip_TensorOrMemRef:$cumulative_sequence_lengths,
    Hip_TensorOrMemRef:$past_sequence_lengths,
    Hip_TensorOrMemRef:$past_key_state,
    Hip_TensorOrMemRef:$past_kv_buffer,
    Hip_TensorOrMemRef:$past_state_lengths,
    Hip_TensorOrMemRef:$selected_indices,
    Hip_TensorOrMemRef:$selected_counts,
    Hip_TensorOrMemRef:$present_key_state,
    Hip_TensorOrMemRef:$present_kv_buffer,
    Hip_TensorOrMemRef:$present_state_lengths,
    I64Attr:$compress_ratio,
    I64Attr:$token_budget,
    F32Attr:$epsilon,
    F32Attr:$scale
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $query `,` $query_norm_weight `,` $key_norm_weight `,`
        $cos_cache `,` $sin_cache `,` $cumulative_sequence_lengths `,`
        $past_sequence_lengths `,` $past_key_state `,` $past_kv_buffer `,`
        $past_state_lengths
        `:` type($query) `,` type($query_norm_weight) `,`
        type($key_norm_weight) `,` type($cos_cache) `,` type($sin_cache) `,`
        type($cumulative_sequence_lengths) `,`
        type($past_sequence_lengths) `,` type($past_key_state) `,`
        type($past_kv_buffer) `,` type($past_state_lengths)
    `)`
    (`key` `(` $key^ `:` type($key) `)`)?
    `outs` `(` $selected_indices `,` $selected_counts `,`
              $present_key_state `,` $present_kv_buffer `,`
              $present_state_lengths
              `:` type($selected_indices) `,` type($selected_counts) `,`
              type($present_key_state) `,` type($present_kv_buffer) `,`
              type($present_state_lengths) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_GemmOp : Hip_DpsOp_WithInfer<"gemm", "Output", [OpStateOpInterface]> {
  let summary = "General matrix multiplication (ONNX Gemm)";
  let description = [{
    Computes Y = alpha * A' * B' + beta * C, where:
      A' = transpose(A) if transA else A
      B' = transpose(B) if transB else B
    Input C is optional and broadcastable to (M, N).
    Implements ONNX Gemm operator (opset 13).
    Uses destination-passing style: output buffer is provided as argument.
    Example:
    ```mlir
    hip.gemm(%ctx) ins(%A, %B, %C :
        memref<128x256xf32, 1>, memref<256x512xf32, 1>, memref<512xf32, 1>)
        outs(%Y : memref<128x512xf32, 1>)
        {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : i64, transB = 0 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,

    // inputs
    Hip_TensorOrMemRef:$input_a,
    Hip_TensorOrMemRef:$input_b,
    Optional<Hip_TensorOrMemRef>:$input_c,  // optional

    //outputs
    Hip_TensorOrMemRef:$output,

    // attributes
    DefaultValuedAttr<F32Attr, "1.0">:$alpha,
    DefaultValuedAttr<F32Attr, "1.0">:$beta,
    DefaultValuedAttr<I64Attr, "0">:$transA,
    DefaultValuedAttr<I64Attr, "0">:$transB
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input_a `,` $input_b (`,` $input_c^)?
        `:` type($input_a) `,` type($input_b) (`,` type($input_c)^)?
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // OpStateOpInterface: construct this instance's per-session GemmState, which
  // holds a shared_ptr to the device-wide hipBLASLt algo table shared across
  // sessions via WeakStore.
  let extraClassDeclaration = [{
    ::mlir::Value generateOpStateInit(::mlir::OpBuilder &builder,
                                      ::mlir::Location loc,
                                      ::mlir::Value statePtr, int32_t slot) {
      return ::mlir::hip::emitOpStateConstruct(
          builder, loc, statePtr, slot, "hipdnn_ep_op_state_construct_gemm",
          {});
    }
  }];
}

def Hip_CumSumOp : Hip_DpsOp_AutoReifyInfer<"cumsum", "Y"> {
  let summary = "Cumulative sum along an axis";
  let description = [{
    Computes the cumulative sum of input tensor elements along the given axis.
    Implements the standard ONNX CumSum operator (opset 14+).

    The `axis` input is a 0-D scalar tensor selecting the reduction axis. The
    `exclusive` attribute (0 / 1) toggles inclusive vs exclusive accumulation,
    and `reverse` (0 / 1) reverses the accumulation direction along the axis.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.cumsum(%ctx) ins(%x, %axis : memref<3x4xf32, 1>, memref<i64, 1>)
                     outs(%y : memref<3x4xf32, 1>)
                     {exclusive = 0 : i64, reverse = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$axis,
    Hip_TensorOrMemRef:$y,
    DefaultValuedAttr<I64Attr, "0">:$exclusive,
    DefaultValuedAttr<I64Attr, "0">:$reverse
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `,` $axis `:` type($x) `,` type($axis) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_PadOp : Hip_DpsOp_WithInfer<"pad", "Output", [AttrSizedOperandSegments]> {
  let summary = "Pad a tensor with constant / reflect / edge / wrap";
  let description = [{
    Pads input tensor along the axes selected by `axes` (or all axes if
    `axes` is empty) according to the `pads` tensor.
    Implements the standard ONNX Pad operator (opset 25+).

    `pads` is a 1-D int64 tensor of shape `[2 * num_axes]` formatted as
    `[x1_begin, ..., xN_begin, x1_end, ..., xN_end]`. `constant_value` is
    an optional scalar used in `constant` mode (default 0). `axes` is an
    optional 1-D int64 tensor selecting which axes the pads apply to;
    when omitted (rank-0 / size-0), all axes are padded.

    The `mode` attribute is one of `"constant"`, `"reflect"`, `"edge"`,
    `"wrap"`.

    `static_lower_pads`, when present, holds the compile-time begin pad of
    every data axis (length = data rank). The lowering then passes the pads
    from host memory and never reads `pads`/`axes`, which avoids a
    device-to-host copy and stream synchronization per call. It is only set
    when no runtime `constant_value` read is needed either.

    `static_constant_value`, when present alongside `static_lower_pads`, is
    the compile-time fill value of a constant-mode pad, typed as the data
    element. The lowering passes it from host memory as well.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.pad(%ctx) ins(%data, %pads : memref<3x2xf32, 1>, memref<4xi64, 1>)
                  cval(%cval : memref<f32, 1>)
                  axes(%axes : memref<2xi64, 1>)
                  outs(%out : memref<3x4xf32, 1>) {mode = "constant"}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$pads,
    Optional<Hip_TensorOrMemRef>:$constant_value,
    Optional<Hip_TensorOrMemRef>:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<StrAttr, "\"constant\"">:$mode,
    OptionalAttr<DenseI64ArrayAttr>:$static_lower_pads,
    OptionalAttr<AnyAttr>:$static_constant_value
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $pads `:` type($data) `,` type($pads) `)`
    (`cval` `(` $constant_value^ `:` type($constant_value) `)`)?
    (`axes` `(` $axes^ `:` type($axes) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input of a Pad that pads nothing. See
  // lib/Dialect/Hip/IR/HipPadCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_TileOp : Hip_DpsOp_WithInfer<"tile"> {
  let summary = "Tile a tensor by repeating along each dimension";
  let description = [{
    Constructs a new tensor by repeating `input` along each dimension by the
    counts specified in `repeats`. Implements the standard ONNX Tile operator.

    `repeats` is a 1-D int64 tensor with the same length as `input`'s rank;
    `output_dim[i] = input_dim[i] * repeats[i]`.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.tile(%ctx) ins(%x, %repeats : memref<2x2xf32, 1>, memref<2xi64, 1>)
                   outs(%y : memref<2x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$repeats,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $repeats `:` type($input) `,` type($repeats) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input of a Tile that repeats nothing. See
  // lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_ExpandOp : Hip_DpsOp_WithInfer<"expand"> {
  let summary = "Broadcast a tensor to a target shape";
  let description = [{
    Broadcasts `input` to the target `shape` following NumPy broadcast rules.
    Implements the standard ONNX Expand operator.

    `shape` is a 1-D int64 tensor describing the target shape (which is
    broadcast against the input shape, so output rank may exceed `shape`'s
    length).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.expand(%ctx) ins(%x, %shape : memref<3x1xf32, 1>, memref<3xi64, 1>)
                     outs(%y : memref<2x3x6xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$shape,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $shape `:` type($input) `,` type($shape) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input of an Expand that broadcasts nothing. See
  // lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_GlobalPoolOp : Hip_DpsOp_AutoReify<"global_pool"> {
  let summary = "Global pooling over spatial dimensions (average / max / lp)";
  let description = [{
    Unified lowering for ONNX GlobalAveragePool / GlobalMaxPool / GlobalLpPool.
    For an input of shape `(N, C, D_1, D_2, ..., D_k)`, produces an output of
    shape `(N, C, 1, 1, ..., 1)` (same rank as input). Each output element is
    a per-`(n, c)` reduction across all spatial elements; `mode` selects the
    reduction:

      * mode=0 (AVERAGE): Y = mean(X[n, c, *...])
      * mode=1 (MAX)    : Y = max(X[n, c, *...])
      * mode=2 (LP)     : Y = pow(sum(pow(|X[n, c, *...]|, p)), 1/p)
                          (LP norm; `p` defaults to 2)

    Both input and output rank must be >= 3 (i.e. at least one spatial dim);
    the dimensions at positions 0 (N) and 1 (C) are passthrough, and every
    spatial dimension in the output is 1.

    The `p` attribute is only meaningful when `mode == 2` (LP); for AVERAGE
    and MAX it is ignored by the runtime.

    Uses destination-passing style: the output buffer is provided.

    Example:
    ```mlir
    hip.global_pool(%ctx) ins(%x : memref<1x3x5x5xf32, 1>)
                          outs(%y : memref<1x3x1x1xf32, 1>)
                          {mode = 0 : i64, p = 2 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    I64Attr:$mode,
    DefaultValuedAttr<I64Attr, "2">:$p
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ReduceProdOp : Hip_DpsOp_Reduction<"reduce_prod"> {
  let summary = "Reduce tensor by multiplying elements along axes";
  let description = [{
    Computes the product of input tensor elements along the specified axes.
    Implements the ONNX ReduceProd operator (opset 18+).

    Uses destination-passing style: output buffer is provided as argument.

    When axes is not provided in ONNX, an empty tensor<0xi64> is passed.
    Combined with noop_with_empty_axes attribute, this enables ONNX-compliant
    optional axes semantics while keeping all operands required.

    `reduced_axes` is set when `axes` is a compile-time constant: the
    normalized, sorted reduced axes. The LLVM lowering derives the inner
    stride from it; without it the stride is inferred from the shapes.

    Example:
    ```mlir
    hip.reduce_prod(%ctx) ins(%data, %axes : memref<3x2x2xf32, 1>, memref<0xi64, 1>)
                          outs(%output : memref<1x1x1xf32, 1>) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$axes,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$noop_with_empty_axes,
    OptionalAttr<DenseI64ArrayAttr>:$reduced_axes
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $axes `:` type($data) `,` type($axes) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Forwards the input when every reduced axis has extent 1. See
  // lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_LessOp : Hip_DpsOp_Broadcast<"less", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Element-wise less-than comparison: c = (a < b)";
  let description = [{
    Compares two input tensors element-wise. Output is a boolean tensor (i1)
    with the broadcast shape. Implements the standard ONNX Less operator.

    Supports multidirectional (NumPy-style) broadcasting.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.less(%ctx) ins(%a, %b : memref<3x4xf32, 1>, memref<3x4xf32, 1>)
                   outs(%c : memref<3x4xi1, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SliceOp : Hip_DpsOp_WithInfer<"slice", "Output", [AttrSizedOperandSegments]> {
  let summary = "Slice a tensor along multiple axes (ONNX Slice fallback)";
  let description = [{
    Native fallback for ONNX Slice when the OnnxToHip pass cannot decompose
    the op to `tensor.extract_slice` (e.g. non-constant slice parameters or
    negative `steps`). Implements the standard ONNX Slice operator semantics:

      output[k] = data[ start[k0]:end[k0]:step[k0],
                         start[k1]:end[k1]:step[k1], ... ]

    `starts` / `ends` are 1-D integer tensors (int32 or int64), one entry per
    axis listed in `axes`. `axes` defaults to `[0, ..., r-1]` when absent and
    `steps` defaults to all-ones. Per-axis negative indices and negative
    steps follow ONNX clamping rules.

    The common case (compile-time constant indices, positive unit stride) is
    handled by an upstream decompose pattern that lowers `onnx.Slice` to
    `tensor.extract_slice` — that path produces a zero-cost view without any
    runtime call. This op exists only to give the fallback path a stable
    DPS-shaped representation to bufferize and lower from.

    `static_starts` and `static_steps`, when present, hold the resolved
    start and step of every data axis (length = data rank; an axis that is not
    sliced has start 0 and step 1), computed at compile time from constant
    `starts`/`ends`/`axes`/`steps` over static extents. The output shape is
    then exact, and the lowering passes them from host memory instead of
    having the runtime read the index tensors back and synchronize the stream.
    The usual case is a constant negative-step slice (a flip).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.slice(%ctx) ins(%data, %starts, %ends : memref<3x4xf32, 1>,
                                                  memref<2xi64, 1>,
                                                  memref<2xi64, 1>)
                    axes(%axes : memref<2xi64, 1>)
                    steps(%steps : memref<2xi64, 1>)
                    outs(%out : memref<3x2xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$starts,
    Hip_TensorOrMemRef:$ends,
    Optional<Hip_TensorOrMemRef>:$axes,
    Optional<Hip_TensorOrMemRef>:$steps,
    Hip_TensorOrMemRef:$output,
    OptionalAttr<DenseI64ArrayAttr>:$static_starts,
    OptionalAttr<DenseI64ArrayAttr>:$static_steps
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $starts `,` $ends `:`
        type($data) `,` type($starts) `,` type($ends) `)`
    (`axes` `(` $axes^ `:` type($axes) `)`)?
    (`steps` `(` $steps^ `:` type($steps) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_GatherNDOp : Hip_DpsOp_WithInfer<"gather_nd"> {
  let summary = "GatherND: gather slices using N-D index tuples";
  let description = [{
    Gathers slices of `data` indexed by the trailing dimension of `indices`.
    Implements the standard ONNX GatherND operator.

    `indices` is an integer tensor whose last dimension defines the rank of
    each index tuple, optionally with `batch_dims` leading batch dims that
    must match `data`. Output rank is
    `q + r - indices_shape[-1] - 1 - batch_dims`, where `q = rank(indices)`
    and `r = rank(data)`.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.gather_nd(%ctx) ins(%data, %indices : memref<2x2xf32, 1>, memref<2x2xi64, 1>)
                        outs(%out : memref<2xf32, 1>) {batch_dims = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$batch_dims
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `:` type($data) `,` type($indices) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ScatterNDOp : Hip_DpsOp_AutoReifyInfer<"scatter_nd"> {
  let summary = "ScatterND: scatter updates into a data tensor using N-D index tuples";
  let description = [{
    Implements the standard ONNX ScatterND operator: produce an `output`
    tensor with the same shape as `data` whose values are `data` copied,
    then `updates` written back at positions specified by `indices`.

    `indices` is an integer tensor whose last dimension `k` (with
    `k <= rank(data)`) defines the rank of each index tuple. When
    `k == rank(data)` each update entry is a scalar; otherwise each entry
    is a contiguous slice of trailing shape `data.shape[k:]`.

    `reduction` selects how an existing value at the target position is
    combined with the new update value:

      * `"none"` (default) — overwrite (`a = b`)
      * `"add"` — accumulate (`a = a + b`)
      * `"mul"` — multiply (`a = a * b`)
      * `"min"` — minimum (`a = min(a, b)`)
      * `"max"` — maximum (`a = max(a, b)`)

    This is the inverse of GatherND.

    Uses destination-passing style: the `output` buffer is provided as an
    argument, and the runtime is responsible for both the initial
    `data → output` copy and the subsequent scatter writes.

    Example:
    ```mlir
    hip.scatter_nd(%ctx) ins(%data, %indices, %updates :
                              memref<4x4x4xf32, 1>,
                              memref<2x1xi64, 1>,
                              memref<2x4x4xf32, 1>)
                          outs(%out : memref<4x4x4xf32, 1>)
                          {reduction = "none"}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$updates,
    Hip_TensorOrMemRef:$output,
    DefaultValuedStrAttr<StrAttr, "none">:$reduction
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $indices `,` $updates `:`
        type($data) `,` type($indices) `,` type($updates) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_TensorScatterOp : Hip_DpsOp_AutoReifyInfer<"tensor_scatter"> {
  let summary = "Write a block of rows into a copy of a buffer at per-batch offsets";
  let description = [{
    `output` is `data` with the rows of `updates` written along `axis`
    (normalized, 1 <= axis < rank), starting at a per-batch offset:

      output[b, ..., w(b, t), ...] = updates[b, ..., t, ...]

    with w(b, t) = offsets[b] + t, taken modulo the axis size when
    `circular`. Without `offsets` every batch writes from row 0. `updates`
    matches `data` in every dim but `axis`, where it can be shorter.

    ONNX TensorScatter (opset 24) lowers to this op, with its past cache as
    `data`, update as `updates` and write_indices as `offsets`; a KV cache
    append is the main use.

    The op reads `data` and writes `output` as separate operands, and IR
    passes may treat them as distinct buffers. The runtime additionally
    accepts `data` and `output` bound to the same buffer by the caller (a
    function argument and a function result sharing storage) and then
    writes only the `updates` rows. That aliasing is not visible in the IR:
    it is only correct when no operation reads `data` after this op, which
    the caller that binds the shared buffer must guarantee. Any other
    overlap with `output` (a `data` that is not exactly `output`, `updates`,
    or `offsets`) fails at runtime.

    Example:
    ```mlir
    hip.tensor_scatter(%ctx) ins(%data, %updates : tensor<2x4x16x8xf16>,
                                 tensor<2x4x?x8xf16>)
        offsets(%offsets : tensor<2xi64>)
        outs(%out : tensor<2x4x16x8xf16>) {axis = 2 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$data,
    Hip_TensorOrMemRef:$updates,
    Optional<Hip_TensorOrMemRef>:$offsets, // [B] i64
    Hip_TensorOrMemRef:$output,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$circular
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $data `,` $updates `:` type($data) `,`
        type($updates) `)`
    (`offsets` `(` $offsets^ `:` type($offsets) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_SignOp : Hip_DpsOp_AutoReifyInfer<"sign", "Y"> {
  let summary = "Element-wise sign: y = sign(x)";
  let description = [{
    Computes the element-wise sign of the input. Returns +1 / 0 / -1 for
    positive / zero / negative elements respectively. Implements the standard
    ONNX Sign operator.

    Lowered via the unified unary elementwise path (wrap_sign).

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.sign(%ctx) ins(%x : memref<3x4xf32, 1>)
                   outs(%y : memref<3x4xf32, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ModOp : Hip_DpsOp_Broadcast<"mod", /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Element-wise modulo / fmod operation";
  let description = [{
    Performs element-wise binary modulo. Implements the standard ONNX Mod
    operator. The semantics depend on the `fmod` attribute:

    * `fmod = 0` (default): integer modulo; sign follows divisor (Python `%`).
    * `fmod = 1`: floating-point fmod; sign follows dividend (C `fmod`).

    Supports multidirectional (NumPy-style) broadcasting.

    Uses destination-passing style: output buffer is provided as argument.

    Example:
    ```mlir
    hip.mod(%ctx) ins(%a, %b : memref<3x4xi32, 1>, memref<3x4xi32, 1>)
                  outs(%c : memref<3x4xi32, 1>) {fmod = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$fmod
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_SizeOp : Hip_DpsOp_AutoReifyInfer<"size", "Y"> {
  let summary = "Total element count of a tensor (ONNX Size, dynamic-shape path)";
  let description = [{
    Implements the runtime path of the standard ONNX Size operator
    (opset 1+) for inputs whose shape is not fully static.

    Statically-shaped Size ops are folded to a single `arith.constant` at
    OnnxToHip time (see SizeConversion.cpp::SizeToConstant), so this op
    is only emitted when at least one input dimension is `?`. The
    HipToLLVM lowering computes `prod(input.shape)` as a runtime i64
    value (using compile-time constants for static dims and descriptor
    `sizes[]` for dynamic dims) and stores it into the rank-0 i64
    output buffer.

    Input  x: ranked tensor / memref of any element type, any rank,
              with at least one dynamic dim.
    Output y: rank-0 i64 tensor / memref (`tensor<i64>` / `memref<i64, 1>`).

    Uses destination-passing style: the output buffer is provided as
    argument.

    Example:
    ```mlir
    hip.size(%ctx) ins(%x : memref<?x?xf16, 1>)
                    outs(%y : memref<i64, 1>)
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `:` type($y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_NonZeroOp : Hip_DpsOp_AutoReify<"nonzero"> {
  let summary = "Indices of non-zero elements (ONNX NonZero)";
  let description = [{
    Implements the standard ONNX NonZero operator (opset 13+):
    returns the indices of the elements that are non-zero in row-major
    order (by dimension), behaving similarly to `numpy.nonzero`.

    Input `x` is a ranked tensor of shape `[D0, D1, ..., D(R-1)]`. Output
    `y` has shape `[R, N]` of element type `i64`, where `R` is the input
    rank and `N` is the (data-dependent) number of non-zero elements.
    The `N` dimension is represented as `?` in MLIR; the compiler
    over-allocates `y` using `numel(x)` as the upper-bound *capacity*
    (`N` columns beyond the true count are left undefined).

    The true count `N` is data-dependent and only known once the kernel
    has scanned the input, so the op also takes a second destination
    `count` (a device `i32` scalar buffer) that the kernel writes with
    the actual number of non-zero elements. Downstream code reads it back
    to the host via `hip.readback_dim` and slices `y` to `[R, N]` so the
    real extent (not the capacity) flows to consumers and to the
    ORT-reported output shape. Two destinations means the op is
    multi-result (`y`, `count`); like the other multi-output DPS ops it does
    not use the single-result inference family (converters pass explicit types).

    Uses destination-passing style: both output buffers are provided as
    arguments.

    Example:
    ```mlir
    hip.nonzero(%ctx) ins(%x : memref<3x4xf16, 1>)
                      outs(%y, %count : memref<2x?xi64, 1>, memref<i32, 1>)
                      {input_data_type = 1 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$y,
    Hip_TensorOrMemRef:$count,
    I64Attr:$input_data_type
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `:` type($x) `)`
    `outs` `(` $y `,` $count `:` type($y) `,` type($count) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_NonMaxSuppressionOp : Hip_DpsOp_AutoReify<"non_max_suppression"> {
  let summary = "Greedy box selection (ONNX NonMaxSuppression)";
  let description = [{
    Implements ONNX NonMaxSuppression (opset 11+). `boxes` is `[B, S, 4]`
    f32, `scores` is `[B, C, S]` f32. The three scalar operands are the
    ONNX `max_output_boxes_per_class` (i64), `iou_threshold` (f32) and
    `score_threshold` (f32); `has_score_threshold` is false when the ONNX
    node omitted the last one, in which case its operand is ignored.

    For every (batch, class) the op keeps boxes in descending score order
    whose IoU with each already kept box is at most `iou_threshold`, up to
    `max_output_boxes_per_class`. `selected` is `[N, 3]` i64 of
    `(batch, class, box)` triples. N is data-dependent: the destination is
    over-allocated to `B * C * S` rows and the true count is written to the
    device i32 scalar `count`, which the converter reads back with
    `hip.readback_dim` to slice `selected` to `[N, 3]`.

    `center_point_box` is 0 for `[y1, x1, y2, x2]` corners and 1 for
    `[x_center, y_center, width, height]`.

    Example:
    ```mlir
    hip.non_max_suppression(%ctx)
        ins(%boxes, %scores, %max, %iou, %score :
            memref<1x?x4xf32, 1>, memref<1x1x?xf32, 1>, memref<i64, 1>,
            memref<f32, 1>, memref<f32, 1>)
        outs(%selected, %count : memref<?x3xi64, 1>, memref<i32, 1>)
        {center_point_box = 0 : i64, has_score_threshold = true}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$boxes,
    Hip_TensorOrMemRef:$scores,
    Hip_TensorOrMemRef:$max_output_boxes_per_class,
    Hip_TensorOrMemRef:$iou_threshold,
    Hip_TensorOrMemRef:$score_threshold,
    Hip_TensorOrMemRef:$selected,
    Hip_TensorOrMemRef:$count,
    I64Attr:$center_point_box,
    BoolAttr:$has_score_threshold
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $boxes `,` $scores `,` $max_output_boxes_per_class
    `,` $iou_threshold `,` $score_threshold `:` type($boxes) `,`
    type($scores) `,` type($max_output_boxes_per_class) `,`
    type($iou_threshold) `,` type($score_threshold) `)`
    `outs` `(` $selected `,` $count `:` type($selected) `,` type($count) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_PoolOp : Hip_DpsOp_AutoReify<"pool"> {
  let summary = "Spatial pooling (ONNX MaxPool / AveragePool / LpPool)";
  let description = [{
    Unified window pooling for ONNX MaxPool / AveragePool / LpPool. For an
    input of shape `(N, C, D_1, D_2, ..., D_k)` (rank = 2 + spatial_rank,
    with spatial_rank in {1, 2, 3}) reduces each sliding window described by
    `kernel_shape`, `strides`, `pads`, and `dilations` into a single output
    element. Output shape is `(N, C, O_1, ..., O_k)`.

    `pool_mode` selects the per-window reduction (values mirror
    HIPDNN_EP_POOL_* in lib/Runtime/hipdnn_ep_runtime.h):

      * pool_mode=0 (AVERAGE): Y = mean over the window
      * pool_mode=1 (MAX)    : Y = max over the window. Element type may be
                             f16/bf16/f32/f64 or i8/ui8/i16/ui16 (integer
                             compare).
      * pool_mode=2 (LP)     : Y = pow(sum(pow(|x|, p)), 1/p)

    Pad positions are never read (they fall outside the input bounds). For
    AVERAGE, `count_include_pad` selects the divisor: 0 = number of in-bounds
    window elements, 1 = full kernel volume (pad cells contribute 0 to the
    sum). For LP, `p` is the norm exponent (>= 1). For MAX, both attributes
    are ignored.

    Canonicalization rewrites an AVERAGE pool whose one window covers the
    whole input (static spatial extents, kernel >= extent, no padding or
    dilation, f16 / f32) to `hip.reduce_mean` over the spatial dims: the mean
    of the H * W input elements, as ONNX Runtime and PyTorch define such a
    pool. That includes a kernel larger than the input, which only
    `ceil_mode` allows: the window positions past the input are not pad
    cells, so neither divisor counts them. It also merges a MAX pool of a
    MAX pool whose result has no other reader into one MAX pool when the
    windows compose on every spatial axis (no padding and an inner stride
    no larger than its kernel, or stride 1 in both) and the merged window
    reads no more input than the two pools.

    Only MAX may produce a second output `Indices` of element type i64
    holding the flattened input index of each selected element (per the ONNX
    spec, indices are a flat 1-D tensor of size `N * C * D_1 * ... * D_k`,
    ignoring padding). AVERAGE / LP always have exactly one output.

    Attributes:
    - pool_mode:    0 = AVERAGE, 1 = MAX, 2 = LP
    - kernel_shape: spatial kernel dims (length = spatial_rank)
    - strides:      spatial strides (length = spatial_rank)
    - pads:         [x1_begin, ..., xk_begin, x1_end, ..., xk_end]
    - dilations:    spatial dilations (length = spatial_rank)
    - ceil_mode:    0 = floor (default), 1 = ceil  (already absorbed into
                    output shape at compile time; passed through for
                    runtime debugging)
    - storage_order: 0 = row-major (default). 1 (column-major) is not
                    supported and rejected at conversion time. MAX only.
    - count_include_pad: AVERAGE divisor selector (default 0). AVERAGE only.
    - p:            LP norm exponent (default 2). LP only.

    Uses destination-passing style: the output buffer (and optional indices
    buffer) are provided as Variadic `outputs`.

    With the `qdq_*` attributes (see Hip_QdqIoAttrs) `input` and the one
    output hold quantized codes of one 8- or 16-bit type, for every mode: the
    kernel dequantizes the elements of a window, reduces them in float and
    quantizes the result. (A MAX pool on i8 / ui8 without the attributes
    compares the codes themselves.)

    With `channels_last = 1` the input is `(N, H, W, C)` and the output
    `(N, H / K, W / K, C)`: the pool reads and writes the tensor
    channels-last. Only the tiling class has that form (`isChannelsLastClass`):
    a static rank-4 AVERAGE or MAX pool of a float type with one output, a
    K x K kernel with stride K (K 2 or 4), no padding, no dilation, H and W
    multiples of K, and no quantized I/O. The values are those of the pool on
    the channels-first tensor. `hip-rocmlir-channels-last` sets it on a pool
    between two members of a channels-last chain (pool-carrier); the
    canonicalization patterns leave such a pool alone.

    Example (2D MaxPool, with indices):
    ```mlir
    hip.pool(%ctx) ins(%x : memref<1x3x32x32xf16, 1>)
                   outs(%y, %idx : memref<1x3x16x16xf16, 1>,
                                   memref<1x3x16x16xi64, 1>)
                   {pool_mode = 1, kernel_shape = [2, 2], strides = [2, 2],
                    pads = [0, 0, 0, 0], dilations = [1, 1],
                    ceil_mode = 0, storage_order = 0,
                    count_include_pad = 0, p = 2}
    ```
  }];

  let arguments = !con((ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$pool_mode,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$ceil_mode,
    I64Attr:$storage_order,
    DefaultValuedAttr<I64Attr, "0">:$count_include_pad,
    DefaultValuedAttr<I64Attr, "2">:$p,
    DefaultValuedAttr<I64Attr, "0">:$channels_last
  ), Hip_QdqIoAttrs);

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  // Whole-input average pool -> hip.reduce_mean.
  // See lib/Dialect/Hip/IR/HipPoolCanonicalize.cpp.
  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Whether the pool, as a channels-first op, is in the class that has a
    /// channels-last form (see `channels_last`); then the window size K, else
    /// 0. Does not look at `channels_last`.
    int64_t getChannelsLastClassKernel();
  }];
}

def Hip_ResizeOp : Hip_DpsOp_AutoReify<"resize",
    [DeclareOpInterfaceMethods<ElementMoveOpInterface>]> {
  let summary = "Spatial resize / interpolation (ONNX Resize)";
  let description = [{
    Implements a subset of ONNX Resize that covers the common image / volume
    upsample-and-downsample patterns.  The runtime kernel takes a copied prefix
    of at most two axes and a trailing window of at most three.  Channels-first
    `(N, C, H, W)` uses that prefix and window `(H, W)`.  Channels-last
    `(N, H, W, C)` uses prefix `(N)`, an empty channel slot, and window
    `(H, W, C)`; the channel extent is unchanged, so that axis is copied.
    Rank is 3, 4, or 5. Element type is f16, bf16, f32, or f64. Nearest also
    accepts matching i8 or ui8; linear does not, because interpolating integer
    codes is not a dequantized resize.

    Supported attribute set (anything outside is rejected at conversion):
      * mode in {"nearest", "linear"}              — encoded as i64
        - 0 = nearest, 1 = linear (N-linear: bilinear / trilinear)
      * coordinate_transformation_mode in
          {"half_pixel", "pytorch_half_pixel", "asymmetric",
           "align_corners"}  — encoded as i64
        - 0 = half_pixel, 1 = asymmetric, 2 = align_corners,
          3 = pytorch_half_pixel (half_pixel, but an output axis of length 1
          samples input coordinate 0)
      * nearest_mode in {"round_prefer_floor"}      — encoded as i64
        - 0 = round_prefer_floor (only used when mode=nearest)

    Per-axis scale is recovered at runtime from the window's input and output
    extents (`scale = in_dim / out_dim`).  `scales` and `sizes` do not appear
    as operands.  The optional `scales` attribute (one f64 per tensor axis,
    ONNX `scales` order) overrides that ratio: when floor(in_dim * scale)
    rounds, e.g. 3 * 1.5 -> 4, ONNX samples with the supplied scale and the
    extent ratio would shift every coordinate.  align_corners ignores it.
    `runtime_scales` (one f64 per window axis, read on the host at run time)
    does the same for a scales vector that does not fold; it requires the
    saved `prefix_count` / `spatial_rank` launch and excludes `scales`.
    A dynamic window extent is filled in at conversion from a
    compile-time constant `scales` vector (scale 1 copies the input dim;
    any other scale is floor(input_dim * scale)).  When `scales` is absent, a
    rank-1 integer `sizes` vector supplies the extents: a constant vector is
    written into the result type, and a runtime vector is read back to host
    indexes that size the output.  That launch may be saved as `prefix_count`
    and `spatial_rank` when a static input extent is paired with a dynamic
    output extent.

    Uses destination-passing style: the output buffer is provided.

    Example (2D bilinear upsample with half_pixel):
    ```mlir
    hip.resize(%ctx) ins(%x : memref<1x3x16x16xf16, 1>)
                     outs(%y : memref<1x3x32x32xf16, 1>)
                     {mode = 1, coord_transform = 0, nearest_mode = 0}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Variadic<F64>:$runtime_scales,
    Hip_TensorOrMemRef:$output,
    I64Attr:$mode,
    I64Attr:$coord_transform,
    I64Attr:$nearest_mode,
    OptionalAttr<F64ArrayAttr>:$scales
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    (`scales` `(` $runtime_scales^ `:` type($runtime_scales) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;

  // Forwards the input of a Resize to the input's own extents. See
  // lib/Dialect/Hip/IR/HipResizeCanonicalize.cpp.
  let hasCanonicalizer = 1;
}

def Hip_GridSampleOp : Hip_DpsOp_AutoReifyInfer<"grid_sample"> {
  let summary = "ONNX GridSample (4D NCHW bilinear / nearest)";
  let description = [{
    Samples a 4-D input `X` of shape (N, C, H_in, W_in) at normalized
    locations from `grid` of shape (N, H_out, W_out, 2).  The last grid
    axis is (x, y) in [-1, 1].  Output Y has shape (N, C, H_out, W_out).

    Attribute encoding (decoded at ONNX->HIP conversion):
      * mode: 0 = nearest, 1 = bilinear (ONNX "bilinear" / "linear")
      * padding_mode: 0 = zeros, 1 = border, 2 = reflection
      * align_corners: 0 or 1 (ONNX default 0)

    Cubic / bicubic interpolation and 5-D (volumetric) sampling are
    rejected at conversion.

    Example:
    ```mlir
    hip.grid_sample(%ctx)
        ins(%x, %grid : memref<1x3x8x8xf32, 1>, memref<1x4x4x2xf32, 1>)
        outs(%y : memref<1x3x4x4xf32, 1>)
        {mode = 1, padding_mode = 0, align_corners = 0}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$grid,
    Hip_TensorOrMemRef:$output,
    I64Attr:$mode,
    I64Attr:$padding_mode,
    I64Attr:$align_corners
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $grid `:` type($input) `,` type($grid)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_RoiAlignOp : Hip_DpsOp_AutoReifyInfer<"roi_align"> {
  let summary = "Region-of-interest align (ONNX RoiAlign)";
  let description = [{
    Pools each region of interest of a 4-D input `X` of shape (N, C, H, W)
    into a fixed (output_height, output_width) grid by averaging (or taking
    the max of) bilinearly interpolated samples.

    `rois` is (num_rois, 4) holding (x1, y1, x2, y2) in input-image
    coordinates; `spatial_scale` maps them onto `X`. `batch_indices` is
    (num_rois) i64 selecting the batch image of each region. Output `Y` is
    (num_rois, C, output_height, output_width); num_rois may be dynamic.

    Attribute encoding (decoded at ONNX->HIP conversion):
      * mode: 0 = avg, 1 = max
      * half_pixel: 1 = "half_pixel" (shift region corners by -0.5),
                    0 = "output_half_pixel" (no shift; regions narrower
                    than one pixel are widened to one)
      * sampling_ratio: samples per bin along each axis; 0 = adaptive,
        ceil(region_extent / output_extent)

    Example:
    ```mlir
    hip.roi_align(%ctx)
        ins(%x, %rois, %idx : memref<1x256x32x32xf32, 1>, memref<?x4xf32, 1>,
                              memref<?xi64, 1>)
        outs(%y : memref<?x256x7x7xf32, 1>)
        {mode = 0, output_height = 7, output_width = 7, sampling_ratio = 2,
         spatial_scale = 6.250000e-02 : f32, half_pixel = 1}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$rois,
    Hip_TensorOrMemRef:$batch_indices,
    Hip_TensorOrMemRef:$output,
    I64Attr:$mode,
    I64Attr:$output_height,
    I64Attr:$output_width,
    I64Attr:$sampling_ratio,
    F32Attr:$spatial_scale,
    I64Attr:$half_pixel
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $input `,` $rois `,` $batch_indices `:`
        type($input) `,` type($rois) `,` type($batch_indices)
    `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

// hip.readback_dim : materialize a kernel-computed runtime extent as a host
// `index`. It synchronizes the stream so the producing kernel has finished,
// then reads back a single device-resident integer `scalar`.
//
// This is the host-side half of the data-dependent dynamic-shape lowering: a
// kernel writes a runtime extent (a count, valid-length, selected-element
// tally, ...) into a small device buffer, and `readback_dim` turns it into a
// host `index` that can size a `tensor.extract_slice`, `tensor.empty`, or
// `hip.alloc_output`.
//
// It is deliberately not `Pure` and not speculatable: it performs a
// device->host copy plus a stream synchronization, and must remain below the
// producing kernel in program order. Non-speculatability is also what stops
// `hip-hoist-alloc-size-arith` from lifting an extent-sized allocation above
// that kernel into the function entry block.
//
// Before (tensor form, after convert-onnx-to-hip):
//   %n = hip.readback_dim(%ctx, %count : tensor<i32>) -> index
// After bufferize:
//   %n = hip.readback_dim(%ctx, %count : memref<i32, 1>) -> index
def Hip_ReadbackDimOp : Hip_Op<"readback_dim",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Synchronize and read a device i32 scalar into a host index";
  let description = [{
    Reads the single integer stored in the device-resident `scalar` buffer
    back to the host as an `index`, after synchronizing the GPU stream so the
    kernel that wrote `scalar` is guaranteed to have completed.

    Has device->host copy + stream-synchronization side effects; it is not
    speculative and must not be hoisted across the kernel that produces
    `scalar`.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$scalar
  );
  let results = (outs Index:$dim);

  let assemblyFormat = [{
    `(` $ctx `,` $scalar `:` type($scalar) `)` attr-dict `->` type($dim)
  }];
}

// hip.readback_scalar : synchronize the stream and read a single
// device-resident scalar of ARBITRARY element type back to a host scalar of
// the same type. The general-purpose sibling of `hip.readback_dim` (which is
// specialised to a non-negative i32 extent and returns `index`): this op
// preserves the operand's element type (i64 / f32 / f16 / ...) and is used
// where the host needs the actual value — e.g. the limit/start/delta of a
// data-dependent `onnx.Range` whose trip count is computed host-side from
// signed integers or floats.
//
// Like `hip.readback_dim` it performs a device->host copy plus a stream
// synchronization, so it is NOT `Pure`/speculatable and must stay below the
// kernel that produced `scalar` in program order. A bare `tensor.extract` /
// `memref.load` of a GPU-written scalar is incorrect on targets where the pool
// is true device memory: the host read races / reads stale memory and yields a
// zero count, collapsing the dynamic dimension. (It accidentally works where
// the pool is UMA-mapped host-accessible memory.)
//
// Before (tensor form, after convert-onnx-to-hip):
//   %v = hip.readback_scalar(%ctx, %limit : tensor<i64>) -> i64
// After bufferize:
//   %v = hip.readback_scalar(%ctx, %limit : memref<i64, 1>) -> i64
def Hip_ReadbackScalarOp : Hip_Op<"readback_scalar",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Synchronize and read a device scalar into a host scalar of the "
                "same element type";
  let description = [{
    Reads the single value stored in the device-resident `scalar` buffer back
    to the host as a value of the SAME element type, after synchronizing the
    GPU stream so the kernel that wrote `scalar` is guaranteed to have
    completed.

    In tensor form, synchronization establishes readiness of the returned
    value, not an independent fence for unrelated work. A rewrite may replace
    it when the same scalar is proven available on the host. Unknown tensor
    values and memref operands retain synchronized readback and must not be
    hoisted across their producer.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$scalar
  );
  let results = (outs AnyTypeOf<[AnyInteger, AnyFloat, Index]>:$value);

  let hasCanonicalizer = 1;

  let assemblyFormat = [{
    `(` $ctx `,` $scalar `:` type($scalar) `)` attr-dict `->` type($value)
  }];
}

// hip.stream_wait : block the host until all work queued on the stream has
// completed. Use it when the host reuses storage that queued work may still
// access and there is no value to read back.
//
//   hip.stream_wait(%ctx)
//   memref.store %n, %slot[%c0] : memref<1xi64>
def Hip_StreamWaitOp : Hip_Op<"stream_wait",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Wait for all queued work on the stream to complete";
  let description = [{
    Synchronizes the GPU stream. Host accesses after this op observe every
    effect of the work queued before it.

    It has side effects on all memory: it must not be removed, reordered, or
    hoisted across queued work or host accesses.
  }];

  let arguments = (ins Hip_ContextType:$ctx);

  let assemblyFormat = "`(` $ctx `)` attr-dict";
}

// hip.check_extent : fail the inference when a run-time extent is not the one
// the following ops were built for. A lowering emits it before it narrows a
// dynamic axis to an extent that the op's contract requires but the types do
// not prove, so an input that breaks the contract is rejected instead of being
// read past its end.
//
//   %n = tensor.dim %b, %c0 : tensor<?x4x2xf32>
//   hip.check_extent(%n, %c3)
//   %b3 = tensor.cast %b : tensor<?x4x2xf32> to tensor<3x4x2xf32>
//
// Both operands are host values, so the check queues no GPU work and does not
// synchronize the stream.
def Hip_CheckExtentOp : Hip_Op<"check_extent", [MemoryEffects<[MemWrite]>]> {
  let summary = "Fail the inference unless two run-time extents are equal";
  let description = [{
    Compares `actual` with `expected` on the host. When they differ, the
    inference stops there and reports an error: no later op of the graph runs.

    The write effect stands for that exit: the op must not be removed,
    duplicated, or moved below an op that relies on the extent. It folds away
    when both operands are the same value or equal constants.
  }];

  let arguments = (ins Index:$actual, Index:$expected);

  let hasCanonicalizeMethod = 1;

  let assemblyFormat = "`(` $actual `,` $expected `)` attr-dict";
}

def Hip_QuantizeLinearOp : Hip_DpsOp_AutoReifyInfer<"quantize_linear"> {
  let summary = "ONNX QuantizeLinear";
  let description = [{
    The linear quantization operator consumes a high-precision tensor, a scale,
    and a zero point to compute the low-precision/quantized tensor.
    The scale factor and zero point must have the same shape, determining
    the quantization granularity. The quantization formula is
    y = saturate((x / y_scale) + y_zero_point).

    `packed_int4` marks an ONNX INT4 / UINT4 target. `$output` and
    `$zero_point` keep their i8 / ui8 element type and logical shape, but only
    the first ceil(numel/2) bytes of `$output` are written: two values per
    byte, low nibble first, over the flattened row-major sequence. The buffer
    is still allocated at the logical element count, so its upper half is left
    untouched, and only a `packed_int4` consumer reads the result correctly.
    Nothing sets this today -- unlike a packed constant, a 4-bit target leaves
    no trace in the IR to detect -- and whatever does must first establish that
    every consumer can be marked as well.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Optional<Hip_TensorOrMemRef>:$zero_point,
    Hip_TensorOrMemRef:$output,
    I64Attr:$axis,
    I64Attr:$block_size,
    I64Attr:$precision,
    I64Attr:$saturate,
    UnitAttr:$packed_int4
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $scale `:`
        type($input) `,` type($scale) `)`
    (`zero_point` `(` $zero_point^ `:` type($zero_point) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_DequantizeLinearOp : Hip_DpsOp_AutoReifyInfer<"dequantize_linear"> {
  let summary = "ONNX DequantizeLinear";
  let description = [{
    The linear dequantization operator. It consumes a quantized tensor,
    a scale, and a zero point to compute the full-precision tensor
    The dequantization formula is y = (x - x_zero_point) * x_scale.
    x_scale and x_zero_point must have the same shape, determining the
    quantization's granularity: a scalar for per-tensor/per-layer
    quantization, a 1-D tensor for per-axis quantization,
    or have a rank identical to the input for blocked quantization.
    See QuantizeLinear for details on quantization granularity.

    `packed_int4` marks an ONNX INT4 / UINT4 source. Those import as i8 / ui8
    at the LOGICAL element count while `$input` and `$zero_point` only hold
    ceil(numel/2) bytes, two values per byte, low nibble first, over the
    flattened row-major sequence. The element type keeps the signedness but
    cannot express the width, so without this flag a consumer reads twice the
    buffer. `$output` and every shape stay logical, so nothing else changes.
    Set by convert-onnx-to-hip from the marker that constant lowering stamps
    on the ONNX op once it sees the halved backing size.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$scale,
    Optional<Hip_TensorOrMemRef>:$zero_point,
    Hip_TensorOrMemRef:$output,
    I64Attr:$axis,
    I64Attr:$block_size,
    UnitAttr:$packed_int4
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $scale `:`
        type($input) `,` type($scale) `)`
    (`zero_point` `(` $zero_point^ `:` type($zero_point) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_QAddOp : Hip_DpsOp_Broadcast<"qadd",
                                     /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Quantized elementwise add with integrated QDQ";
  let description = [{
    Quantized elementwise add. Performs element-wise binary
    addition (with Numpy-style broadcasting support).
    This operator supports multidirectional (i.e., Numpy-style) broadcasting
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,           // Left operand (quant)
    Hip_TensorOrMemRef:$rhs,           // Right operand (quant)
    Hip_TensorOrMemRef:$output,        // Output buffer (quant)
    F32Attr:$lhs_scale,                // Quantization scale for LHS
    I64Attr:$lhs_zp,                   // Quantization zeropoint for LHS
    F32Attr:$rhs_scale,                // Quantization scale for RHS
    I64Attr:$rhs_zp,                   // Quantization zeropoint for RHS
    F32Attr:$output_scale,             // Dequantization scale for output
    I64Attr:$output_zp                 // Quantization zeropoint for output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_QMulOp : Hip_DpsOp_Broadcast<"qmul",
                                     /*operandGetters=*/["Lhs", "Rhs"]> {
  let summary = "Quantized elementwise mul with integrated QDQ";
  let description = [{
    Quantized elementwise multiply. Performs element-wise binary
    multiplication (with Numpy-style broadcasting support).
    This operator supports multidirectional (i.e., Numpy-style) broadcasting

    both operand scales collapse into a single coefficient:

      OUT = saturate(round(M * (lhs - lhs_zp) * (rhs - rhs_zp)) + output_zp)
      M   = lhs_scale * rhs_scale / output_scale

  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,           // Left operand (quant)
    Hip_TensorOrMemRef:$rhs,           // Right operand (quant)
    Hip_TensorOrMemRef:$output,        // Output buffer (quant)
    F32Attr:$lhs_scale,                // Quantization scale for LHS
    I64Attr:$lhs_zp,                   // Quantization zeropoint for LHS
    F32Attr:$rhs_scale,                // Quantization scale for RHS
    I64Attr:$rhs_zp,                   // Quantization zeropoint for RHS
    F32Attr:$output_scale,             // Dequantization scale for output
    I64Attr:$output_zp                 // Quantization zeropoint for output
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_QMatMulOp : Hip_DpsOp_WithInfer<"qmatmul", "Y", [SameVariadicOperandSize]> {
  let summary = "Quantized matrix multiplication with integrated QDQ";
  let description = [{
    Fuses DequantizeLinear x2 -> MatMul -> QuantizeLinear into a single
    integer-domain batched GEMM. With `acc[m,n] = sum_k A[m,k]*B[k,n]`,
    `rowA[m] = sum_k A[m,k]` and `colB[n] = sum_k B[k,n]`:

    ```
    Y[m,n] = saturate(round(M * (acc[m,n] - z_b * rowA[m]
                                          - A_zero_point * colB[n]
                                          + K * A_zero_point * z_b))
                      + Y_zero_point)
    ```

    B's quantization form decides where `M` and `z_b` come from:

    * Per-tensor, via the `B_scale` / `B_zero_point` attributes. Both are
      scalar, so `M = A_scale * B_scale / Y_scale` folds at lowering time.
    * Per-output-column, via the `B_scales` / `B_zero_points` operands, one
      value each per column of the [K, N] weight, with `B_quant_axis` naming
      that column axis. `z_b = B_zero_points[n]` and
      `M = (A_scale / Y_scale) * B_scales[n]`, so only `A_scale / Y_scale`
      folds and the kernel indexes the rest by column.

    `packed_int4` means BOTH `$B` and `$B_zero_points` carry two 4-bit values
    per backing byte, low nibble first over the flattened row-major sequence,
    while their types keep the logical element count and an 8-bit element type
    -- the same convention as hip.qconv and hip.dequantize_linear. Absent, both
    are full-width 8-bit. The element type's signedness decides how a value is
    widened, so a consumer must not ignore it.

    Examples:
    ```mlir
    hip.qmatmul(%ctx) ins(%A, %B : memref<64x128xi8, 1>, memref<128x32xi8, 1>)
                      outs(%Y : memref<64x32xi8, 1>)
                      {A_scale = 2.500000e-01 : f32, A_zero_point = -5 : i64,
                       B_scale = 1.250000e-01 : f32, B_zero_point = 3 : i64,
                       Y_scale = 5.000000e-01 : f32, Y_zero_point = 7 : i64}

    hip.qmatmul(%ctx) ins(%A, %B, %Bs, %Bz : memref<128x2048xui16, 1>,
                                             memref<2048x3072xi8, 1>,
                                             memref<3072xf32, 1>,
                                             memref<3072xi8, 1>)
                      outs(%Y : memref<128x3072xui16, 1>)
                      {A_scale = 1.000000e-03 : f32, A_zero_point = 32768 : i64,
                       Y_scale = 2.000000e-03 : f32, Y_zero_point = 32768 : i64,
                       B_quant_axis = 1 : i64, packed_int4}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$A,                      // Left operand (quantized)
    Hip_TensorOrMemRef:$B,                      // Right operand (quantized)
    Optional<Hip_TensorOrMemRef>:$B_scales,     // f32 [N], per-column form
    Optional<Hip_TensorOrMemRef>:$B_zero_points,// [N] in B's storage type
    Hip_TensorOrMemRef:$Y,                      // Output buffer, DPS init
    F32Attr:$A_scale,
    I64Attr:$A_zero_point,
    OptionalAttr<F32Attr>:$B_scale,
    OptionalAttr<I64Attr>:$B_zero_point,
    F32Attr:$Y_scale,
    I64Attr:$Y_zero_point,
    DefaultValuedAttr<I64Attr, "0">:$transA,
    DefaultValuedAttr<I64Attr, "0">:$transB,
    OptionalAttr<I64Attr>:$B_quant_axis,
    UnitAttr:$packed_int4
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $A `,` $B (`,` $B_scales^ `,` $B_zero_points)? `:`
        type($A) `,` type($B)
        (`,` type($B_scales)^ `,` type($B_zero_points))? `)`
    `outs` `(` $Y `:` type($Y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_QGemmOp : Hip_DpsOp_WithInfer<"qgemm", "Y", [AttrSizedOperandSegments]> {
  let summary = "Quantized general matrix multiplication with integrated QDQ";
  let description = [{
    Fuses DequantizeLinear on A, B and the optional bias C, an ONNX Gemm, and a
    QuantizeLinear on its result into one integer-domain GEMM, without
    materializing any dequantized value.

    ```
    a = (A - A_zero_point) * A_scale
    b = (B - B_zero_point) * B_scale
    c = (C - C_zero_point) * C_scale
    Y = saturate(round((alpha * a' @ b' + beta * c) / Y_scale) + Y_zero_point)
    ```

    `a'` is `a` transposed when `transA` is 1 and `b'` is `b` transposed when
    `transB` is 1, so that `a'` is [M, K], `b'` is [K, N] and Y is [M, N]; `c`
    is unidirectionally broadcast to [M, N].

    Operands:
    * `$ctx` -- HIP execution context.
    * `$A` -- rank-2 quantized left operand, 8- or 16-bit integer element type.
    * `$B` -- rank-2 quantized right operand, always 8-bit integer storage,
      which at `B_bits` 4 holds two values per byte.
    * `$B_scales`, `$B_zero_points` -- optional per-N quantization of B, both
      rank-1 with N elements, typed f32 and B's element type. Both are present
      or neither is, and they replace the `B_scale` / `B_zero_point` attributes
      so that `b[k, n]` uses `B_scales[n]` and `B_zero_points[n]`. N is B's
      dimension 1, or dimension 0 under `transB`.
    * `$C` -- optional bias of rank 2 or less, 8-, 16- or 32-bit integer element
      type. When it is absent the `beta * c` term is dropped and `beta` is
      ignored.
    * `$Y` -- quantized output buffer and DPS init, [M, N], 8- or 16-bit integer
      element type.

    Attributes, with defaults in parentheses. Every scale is f32 and every zero
    point an i64 applying to a whole tensor:
    * `A_scale`, `A_zero_point`, `Y_scale`, `Y_zero_point` -- required.
    * `B_scale` (1.0), `B_zero_point` (0) -- left at these identity values when
      the per-N operands are used.
    * `C_scale` (1.0), `C_zero_point` (0) -- ignored when `$C` is absent.
    * `B_bits` (8) -- storage width of `$B`, and of `$B_zero_points` when that
      operand is present; 4 or 8. At 4 both keep their logical shape and 8-bit
      element type while each backing byte holds TWO values, low nibble first
      over the flattened row-major sequence. The element type's signedness
      still selects how a nibble is widened, signed for `i8` and unsigned for
      `ui8`.
    * `alpha` (1.0), `beta` (1.0) -- the ONNX Gemm scalars used above.
    * `transA` (0), `transB` (0) -- the transpose flags used above.

    Example:
    ```mlir
    hip.qgemm(%ctx) ins(%A, %B, %C : memref<64x128xi8, 1>,
                                     memref<128x32xi8, 1>, memref<32xi32, 1>)
                    outs(%Y : memref<64x32xi8, 1>)
                    {A_scale = 2.500000e-01 : f32, A_zero_point = -5 : i64,
                     B_scale = 1.250000e-01 : f32, B_zero_point = 3 : i64,
                     C_scale = 3.125000e-02 : f32, C_zero_point = 0 : i64,
                     Y_scale = 5.000000e-01 : f32, Y_zero_point = 7 : i64}

    hip.qgemm(%ctx) ins(%A, %B : memref<64x128xui16, 1>, memref<32x128xi8, 1>)
                    b_per_channel(%Bs, %Bzp : memref<32xf32, 1>,
                                              memref<32xi8, 1>)
                    outs(%Y : memref<64x32xui16, 1>)
                    {A_scale = 2.500000e-01 : f32, A_zero_point = 5 : i64,
                     B_bits = 4 : i64, transB = 1 : i64,
                     Y_scale = 5.000000e-01 : f32, Y_zero_point = 7 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$A,             // Left operand (quantized)
    Hip_TensorOrMemRef:$B,             // Right operand (quantized)
    Optional<Hip_TensorOrMemRef>:$B_scales,      // f32 [N], per-N-channel
    Optional<Hip_TensorOrMemRef>:$B_zero_points, // [N], B's storage type
    Optional<Hip_TensorOrMemRef>:$C,   // Bias (quantized), broadcast to [M, N]
    Hip_TensorOrMemRef:$Y,             // Output buffer (quantized), DPS init
    F32Attr:$A_scale,
    I64Attr:$A_zero_point,
    DefaultValuedAttr<F32Attr, "1.0">:$B_scale,
    DefaultValuedAttr<I64Attr, "0">:$B_zero_point,
    DefaultValuedAttr<I64Attr, "8">:$B_bits,
    DefaultValuedAttr<F32Attr, "1.0">:$C_scale,
    DefaultValuedAttr<I64Attr, "0">:$C_zero_point,
    F32Attr:$Y_scale,
    I64Attr:$Y_zero_point,
    DefaultValuedAttr<F32Attr, "1.0">:$alpha,
    DefaultValuedAttr<F32Attr, "1.0">:$beta,
    DefaultValuedAttr<I64Attr, "0">:$transA,
    DefaultValuedAttr<I64Attr, "0">:$transB
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(`
        $A `,` $B (`,` $C^)?
        `:` type($A) `,` type($B) (`,` type($C)^)?
    `)`
    (`b_per_channel` `(` $B_scales^ `,` $B_zero_points `:`
        type($B_scales) `,` type($B_zero_points) `)`)?
    `outs` `(` $Y `:` type($Y) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];

  let hasVerifier = 1;
}

def Hip_QConvOp : Hip_DpsOp_AutoReifyInfer<"qconv"> {
  let summary = "Quantized 1x1 convolution with integrated QDQ";
  let description = [{
    Fuses the common weight-quantized convolution chain

      DQ(input) + DQ(weights) -> Conv -> Q

    without materializing the dequantized activation, dequantized weights, or
    full-precision output. The initial supported form has UINT16 per-tensor
    input/output quantization and 4-bit weights quantized per output channel
    (`weight_axis` 0).

    Input and output scales/zero-points are scalar attributes: the fusion only
    fires on per-tensor activation quantization, so the three coefficients fold
    into the instruction stream. Weight scales and zero-points stay operands
    because they hold one value per output channel, and because they routinely
    arrive as external constants whose values are not readable at fusion time.

    `packed_int4` means BOTH `$weights` and `$weight_zero_points` carry two
    4-bit values per backing byte, low nibble first over the flattened
    row-major sequence, while their types keep the logical element count and an
    8-bit element type -- the same convention as hip.dequantize_linear. The
    element type's signedness selects INT4 (i8) or UINT4 (ui8); the two differ
    in how a nibble is widened, so a consumer must not ignore it.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,              // UINT16 quantized activation
    Hip_TensorOrMemRef:$weights,            // packed 4-bit weights, i8/ui8 typed
    Hip_TensorOrMemRef:$weight_scales,      // f32 [Cout]
    Hip_TensorOrMemRef:$weight_zero_points, // packed 4-bit [Cout], i8/ui8 typed
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output,             // UINT16 quantized output
    F32Attr:$input_scale,
    I64Attr:$input_zp,
    F32Attr:$output_scale,
    I64Attr:$output_zp,
    I64Attr:$weight_axis,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$group,
    UnitAttr:$packed_int4
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $weights `,` $weight_scales `,`
        $weight_zero_points (`,` $bias^)? `:`
        type($input) `,` type($weights) `,` type($weight_scales) `,`
        type($weight_zero_points) (`,` type($bias)^)? `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

// Native onnx.QLinearConv. Distinct from hip.qconv, which is the W4A16 1x1
// DequantizeLinear + Conv + QuantizeLinear fusion.
def Hip_QLinearConvOp : Hip_DpsOp_AutoReifyInfer<"qlinear_conv"> {
  let summary = "ONNX QLinearConv";
  let description = [{
    8-bit grouped 2D convolution with the ONNX QLinearConv quantization:

      acc = conv(x - x_zp, w - w_zp) + B
      y = saturate(round(acc * x_scale * w_scale / y_scale) + y_zp)

    Bias is optional, int32, and already quantized at scale `x_scale * w_scale`
    with zero point 0. Input and output scales and zero points are per-tensor.
    Weight scale and zero point are per-tensor or per output channel.

    This op is not hip.qconv. hip.qconv fuses a W4A16 QDQ chain and only
    implements a 1x1 unit-stride convolution.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$input_scale,
    Hip_TensorOrMemRef:$input_zero_point,
    Hip_TensorOrMemRef:$weights,
    Hip_TensorOrMemRef:$weight_scale,
    Hip_TensorOrMemRef:$weight_zero_point,
    Hip_TensorOrMemRef:$output_scale,
    Hip_TensorOrMemRef:$output_zero_point,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$group
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $input_scale `,` $input_zero_point `,`
        $weights `,` $weight_scale `,` $weight_zero_point `,` $output_scale `,`
        $output_zero_point (`,` $bias^)? `:`
        type($input) `,` type($input_scale) `,` type($input_zero_point) `,`
        type($weights) `,` type($weight_scale) `,` type($weight_zero_point) `,`
        type($output_scale) `,` type($output_zero_point) (`,` type($bias)^)? `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

// The integer core of hip.qlinear_conv, as MIGraphX's quant_convolution.
def Hip_QuantConvOp : Hip_DpsOp_AutoReifyInfer<"quant_conv"> {
  let summary = "8-bit grouped 2D convolution with an i32 result";
  let description = [{
    Computes the integer convolution

      acc = conv(x - offset, w)

    with exact i32 accumulation. `offset` is 128 for a ui8 input and 0 for an
    i8 input, so `x - offset` is always an i8 value. Padding contributes 0
    to the sum. The weights are i8.

    The op has no zero points, scales, or bias. hip-fuse-rocmlir-anchor creates
    it inside a rocMLIR kernel, together with the constant zero-point correction
    and the f32 scale epilogue. The op has no lowering outside a rocMLIR kernel.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$weights,
    Hip_TensorOrMemRef:$output,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    I64ArrayAttr:$dilations,
    I64Attr:$group
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $weights `:`
        type($input) `,` type($weights) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

// Native onnx.QLinearMatMul. Distinct from hip.qmatmul, which fuses
// DequantizeLinear + MatMul + QuantizeLinear.
def Hip_QLinearMatMulOp : Hip_DpsOp_AutoReifyInfer<"qlinear_matmul"> {
  let summary = "ONNX QLinearMatMul";
  let description = [{
    Rank-2 8-bit matrix product with the ONNX QLinearMatMul quantization:

      acc = matmul(a - a_zp, b - b_zp)
      y = saturate(round(acc * a_scale * b_scale / y_scale) + y_zp)

    `a` is [M, K], `b` is [K, N], and `y` is [M, N]. All three shapes are
    static. A's and Y's scale and zero point are one element. B's scale and
    zero point are one element, or one value per output column. The integer
    product accumulates in int64, then the f32 scale is applied with rintf
    (round to nearest, ties to even).

    This op is not hip.qmatmul. hip.qmatmul fuses a QDQ chain and does not
    accept onnx.QLinearMatMul.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$a,
    Hip_TensorOrMemRef:$a_scale,
    Hip_TensorOrMemRef:$a_zero_point,
    Hip_TensorOrMemRef:$b,
    Hip_TensorOrMemRef:$b_scale,
    Hip_TensorOrMemRef:$b_zero_point,
    Hip_TensorOrMemRef:$y_scale,
    Hip_TensorOrMemRef:$y_zero_point,
    Hip_TensorOrMemRef:$output
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $a `,` $a_scale `,` $a_zero_point `,`
        $b `,` $b_scale `,` $b_zero_point `,` $y_scale `,` $y_zero_point `:`
        type($a) `,` type($a_scale) `,` type($a_zero_point) `,`
        type($b) `,` type($b_scale) `,` type($b_zero_point) `,`
        type($y_scale) `,` type($y_zero_point) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

// The integer core of hip.qlinear_matmul, as MIGraphX's quant_dot.
def Hip_QuantMatmulOp : Hip_DpsOp_AutoReifyInfer<"quant_matmul"> {
  let summary = "8-bit rank-2 matrix product with an i32 result";
  let description = [{
    Computes the integer matrix product

      acc = matmul(a - offset, b)

    with exact i32 accumulation. `a` is [M, K], `b` is [K, N], and `acc` is
    [M, N]. `offset` is 128 for a ui8 `a` and 0 for an i8 `a`, so
    `a - offset` is always an i8 value. `b` is i8.

    The op has no zero points or scales. hip-fuse-rocmlir-anchor creates it
    inside a rocMLIR kernel, together with the constant zero-point correction
    and the requantize epilogue. The op has no lowering outside a rocMLIR
    kernel.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$a,
    Hip_TensorOrMemRef:$b,
    Hip_TensorOrMemRef:$output
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $a `,` $b `:` type($a) `,` type($b) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_QLpNormalizationOp : Hip_DpsOp_AutoReifyInfer<"qlpnormalization"> {
  let summary = "Quantized LpNormalization (L2) with integrated QDQ";
  let description = [{
    Fuses DequantizeLinear -> LpNormalization -> QuantizeLinear.

    The match is UINT16 per-tensor input/output quantization, `p = 2`, and
    normalization over the trailing axis. That is the same math as RMS norm
    with `scale = 1/sqrt(N)` and `epsilon = 0`:

      y = Q( L2(DQ(x)) )

    Input and output scales/zero-points stay separate attributes: the models
    almost never share them, so requantization is part of the fused op.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    F32Attr:$input_scale,
    I64Attr:$input_zp,
    F32Attr:$output_scale,
    I64Attr:$output_zp,
    I64Attr:$axis,
    I64Attr:$p
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

def Hip_ReduceProductOp : Hip_DpsOp_AutoReifyInfer<"reduce_product"> {
  let summary = "Sum or mean of an elementwise product along axes";
  let description = [{
    The reduction of `lhs * rhs` along `reduced_axes`:

      output = sum (mean = 0) or mean (mean = 1) over reduced_axes of
               broadcast(lhs) * broadcast(rhs)

    It stands for a `hip.mul` read only by a `hip.reduce_sum` or
    `hip.reduce_mean` (`hip-fuse-reduce-of-product`): one kernel reads the two
    operands and writes the reduced tensor, and the product tensor is never
    written. `lhs` and `rhs` may be one value (a sum of squares).

    The operands have static shapes, broadcast against each other under the
    NumPy rules, and have one element type, f16 or f32; the products are
    accumulated in fp32. `reduced_axes` are axes of the broadcast shape,
    ascending and adjacent (one run). Along that run each operand has either
    the extents of the broadcast shape or extent 1 throughout. With
    `keepdims = 1` the output keeps the reduced axes with extent 1, otherwise
    it drops them.

    Example (a blend of two planes with per-pixel weights):
    ```mlir
    hip.reduce_product(%ctx) ins(%planes, %weights : tensor<1x2x32x32x32xf32>,
                                 tensor<1x2x1x32x32xf32>)
                             outs(%init : tensor<1x32x32x32xf32>)
                             {reduced_axes = array<i64: 1>, keepdims = 0 : i64,
                              mean = 0 : i64}
    ```
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$lhs,
    Hip_TensorOrMemRef:$rhs,
    Hip_TensorOrMemRef:$output,
    DenseI64ArrayAttr:$reduced_axes,
    DefaultValuedAttr<I64Attr, "1">:$keepdims,
    DefaultValuedAttr<I64Attr, "0">:$mean
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SinkhornNormOp : Hip_DpsOp_AutoReifyInfer<"sinkhorn_norm"> {
  let summary = "Alternating normalization of a 4x4 matrix";
  let description = [{
    Adds `epsilon` to the input, then repeatedly normalizes a rank-4 FP16
    tensor over two alternating axes:

      x = input + epsilon
      x_next = x / (ReduceSum(x, axis) + epsilon)

    `epsilon_bits` stores the exact IEEE-754 binary16 bit pattern.
    The leading dimensions are dynamic batch and sequence dimensions. The
    trailing dimensions are 4x4. `axes` contains the two normalized axes in
    iteration order, and `iterations` is a compile-time trip count.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    I64Attr:$epsilon_bits,
    I64Attr:$iterations,
    DenseI64ArrayAttr:$axes
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_QSigmoidOp : Hip_DpsOp_AutoReifyInfer<"qsigmoid"> {
  let summary = "Quantized Sigmoid with integrated QDQ";
  let description = [{
    Fuses DequantizeLinear -> Sigmoid -> QuantizeLinear.

    The match is UINT16 per-tensor input/output quantization:

      y = Q( sigmoid(DQ(x)) )

    Input and output scales/zero-points stay separate attributes: LoRA/ORC
    never share them, so requantization is part of the fused op.
  }];

  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output,
    F32Attr:$input_scale,
    I64Attr:$input_zp,
    F32Attr:$output_scale,
    I64Attr:$output_zp
  );

  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
}

//===----------------------------------------------------------------------===//
// Projections by packed weights over Q8_1 activations, and attention over a
// cached token-major KV state.
//
// Packed weights are rank-1 `ui8` views of a logical `[N, K]` matrix in one of
// GGML's block formats (`format`, a name of hip/kquant_abi.h's
// HIP_KQUANT_FORMATS), read in place: the K-quants "q2_k" to "q6_k" and the
// I-quants "iq1_s" to "iq4_xs" in blocks of 256 values, and "q4_0", "q4_1",
// "q5_0", "q5_1", "q8_0", "iq4_nl" and "mxfp4" in blocks of 32; K is a whole
// number of blocks. A Q8_1 activation is
// `[..., M, (K / 32) * 36]` `ui8`: per 32 values an F16 scale, a 16-bit sum
// field and 32 signed quants. The sum field holds the F16 `scale * sum(quants)`
// or, when the activation is a single row, the exact signed `sum(quants)`
// integer bits (hip/kquant_abi.h). Only Q4_K and Q5_K read the sum.
//===----------------------------------------------------------------------===//

def Hip_QuantizeQ8_1Op : Hip_DpsOp_AutoReifyInfer<"quantize_q8_1"> {
  let summary = "Quantize an F32 activation into Q8_1 blocks";
  let description = [{
    Quantizes `activation` `[..., M, K]` (F32, `K` a multiple of 32) into the
    Q8_1 layout `[..., M, (K / 32) * 36]` (`ui8`) that the `kquant_*_q8_1`
    projections read, so several projections of one activation quantize it
    once.

    The value quantized may be made from the activation on the way, each step
    an F32 operation as the elementwise ops it stands for: `x * input_scale`,
    then `input_activation` ("silu": `v / (1 + exp(-v))` as `hip.swish`;
    "relu_sqr": `max(v, 0)` squared, as `hip.leaky_relu` of alpha 0 then
    `hip.mul` of the result by itself), then times the optional `gate` (F32,
    the activation's shape) after `gate_activation` ("sigmoid":
    `1 / (1 + exp(-g))`, or "none").

    Example:
    ```mlir
    hip.quantize_q8_1(%ctx) ins(%x : memref<1x1x4x3072xf32, 1>)
        outs(%q : memref<1x1x4x3456xui8, 1>) {K = 3072 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$activation,
    Optional<Hip_TensorOrMemRef>:$gate,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    DefaultValuedAttr<F32Attr, "1.0f">:$input_scale,
    DefaultValuedStrAttr<StrAttr, "none">:$input_activation,
    DefaultValuedStrAttr<StrAttr, "sigmoid">:$gate_activation
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $activation `:` type($activation) `)`
    (`gate` `(` $gate^ `:` type($gate) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let builders = [
    // The plain quantization: no scale, activation or gate on the way.
    OpBuilder<(ins "TypeRange":$resultTensors, "Value":$ctx,
                   "Value":$activation, "Value":$output, "IntegerAttr":$K), [{
      build($_builder, $_state, resultTensors, ctx, activation,
            /*gate=*/Value(), output, K, $_builder.getF32FloatAttr(1.0f),
            $_builder.getStringAttr("none"),
            $_builder.getStringAttr("sigmoid"));
    }]>,
    OpBuilder<(ins "Value":$ctx, "Value":$activation, "Value":$output,
                   "IntegerAttr":$K), [{
      build($_builder, $_state, ctx, activation, /*gate=*/Value(), output, K,
            $_builder.getF32FloatAttr(1.0f), $_builder.getStringAttr("none"),
            $_builder.getStringAttr("sigmoid"));
    }]>
  ];
  let hasVerifier = 1;
}

def Hip_RmsNormQ8_1Op : Hip_DpsOp_AutoReify<"rms_norm_q8_1"> {
  let summary = "RMS normalization of groups into a Q8_1 activation";
  let description = [{
    F32 `input`, rows of `K` values (any shape of as many values as the
    Q8_1 `output` `[..., (K / 32) * 36]` (`ui8`) has rows times K), each
    group of `group_width` consecutive values of a row RMS-normalized
    (`epsilon`) and multiplied by `gamma` (F32, `group_width` values, or K:
    a weight a group), then quantized: hip.rms_norm then hip.quantize_q8_1.
    With `gate` (F32, the input's shape) the value normalized is
    `input * gate / (1 + exp(-gate))` (hip.swiglu of the gate and the input
    first: Mamba-2's gated norm). `group_width` is a multiple of 32 that
    divides K.

    Example:
    ```mlir
    hip.rms_norm_q8_1(%ctx) ins(%y, %w : memref<1x1x4x4096xf32, 1>,
                                         memref<8x512xf32, 1>)
        gate(%z : memref<1x1x4x4096xf32, 1>)
        outs(%q : memref<1x1x4x4608xui8, 1>)
        {K = 4096 : i64, group_width = 512 : i64, epsilon = 1.0e-05 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$gamma,
    Optional<Hip_TensorOrMemRef>:$gate,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    I64Attr:$group_width,
    F32Attr:$epsilon
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $gamma `:` type($input) `,`
    type($gamma) `)`
    (`gate` `(` $gate^ `:` type($gate) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_QuantizeQ8_1RowScaledOp :
    Hip_DpsOp_AutoReify<"quantize_q8_1_row_scaled",
                        [AttrSizedOperandSegments]> {
  let summary = "Quantize rows divided by a power of two of their magnitude";
  let description = [{
    Each row `[K]` of F32 `activation` `[..., K]` (`K` a multiple of 32) is
    divided by its divisor
    `exp(exp_scale * clamp(ceil(log_scale * log(amax_scale * max|row|)),
    exponent_min, exponent_max))`, each step one F32 operation, and quantized
    into Q8_1 `outputs[0]` `[..., (K / 32) * 36]` (`ui8`) as
    `hip.quantize_q8_1` does; the divisors go to F32 `outputs[1]`
    `[..., 1]`, each times its row's value of the optional F32
    `multipliers` (`outputs[1]`'s shape) when given: a product the
    divisor is multiplied back into later, folded in. With `exp_scale` =
    ln 2 the divisor is a power of two that
    keeps a row's values, and so its Q8_1 block sums, within a bound
    (llama.cpp's rescaling of an expert's activation before its down
    projection, whose product it multiplies back).

    Example:
    ```mlir
    hip.quantize_q8_1_row_scaled(%ctx) ins(%x : memref<1x1x8x512xf32, 1>)
        outs(%q, %s : memref<1x1x8x576xui8, 1>, memref<1x1x8x1xf32, 1>)
        {K = 512 : i64, amax_scale = 9.765625e-04 : f32,
         log_scale = 1.44269502 : f32, exponent_min = 0.0 : f32,
         exponent_max = 127.0 : f32, exp_scale = 0.693147182 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$activation,
    Optional<Hip_TensorOrMemRef>:$multipliers,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$K,
    F32Attr:$amax_scale,
    F32Attr:$log_scale,
    F32Attr:$exponent_min,
    F32Attr:$exponent_max,
    F32Attr:$exp_scale
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $activation `:` type($activation) `)`
    (`multipliers` `(` $multipliers^ `:` type($multipliers) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SkipRmsNormQ8_1Op : Hip_DpsOp_AutoReify<"skip_rms_norm_q8_1",
                                                [AttrSizedOperandSegments]> {
  let summary = "Residual add and RMS normalization into a Q8_1 activation";
  let description = [{
    `outputs[0] = input + skip` (F32, rank 4, trailing extent `K`), then
    `RMSNorm(outputs[0]) * gamma` quantized into Q8_1 as `outputs[1]`
    (`[D0, D1, D2, (K / 32) * 36]` `ui8`): `hip.skip_rms_norm` whose
    normalized value packed-weight projections read. An optional
    `outputs[2]` (F32, the input's shape) receives the normalized value too,
    for its other readers. `K` is a multiple of 32. With `skip_gamma`
    (F32 `[K]`) the skip is RMS-normalized first (`skip_epsilon`) and
    multiplied by it: a sandwich norm's post-norm of a block's output, added
    to the residual stream.

    Example:
    ```mlir
    hip.skip_rms_norm_q8_1(%ctx)
        ins(%input, %skip, %gamma : memref<1x1x4x3072xf32, 1>,
            memref<1x1x4x3072xf32, 1>, memref<3072xf32, 1>)
        outs(%sum, %q : memref<1x1x4x3072xf32, 1>, memref<1x1x4x3456xui8, 1>)
        {K = 3072 : i64, epsilon = 1.0e-05 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$skip,
    Hip_TensorOrMemRef:$gamma,
    Optional<Hip_TensorOrMemRef>:$skip_gamma,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$K,
    F32Attr:$epsilon,
    DefaultValuedAttr<F32Attr, "0.0f">:$skip_epsilon
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `,` $skip `,` $gamma `:`
    type($input) `,` type($skip) `,` type($gamma) `)`
    (`skip_norm` `(` $skip_gamma^ `:` type($skip_gamma) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_RowProgramOp : Hip_DpsOp_AutoReify<"row_program",
                                           [AttrSizedOperandSegments]> {
  let summary = "A chain of row-wise operations, one launch";
  let description = [{
    Runs `code` (hip_row_program's instructions, 4 i32 each: an opcode, a
    destination and two operands; hip_custom_kernels.h) on each row of K
    values: F32 or F16 `rows` (each `[..., K]`, the same rows) loaded into
    `registers` row registers as F32, RMS norms into scalar slots, centering
    on the mean, products and sums with F32 `vectors` (K values, or one),
    GELU, and stores into `outputs` - F32 or F16 rows `[..., K]`, or Q8_1
    rows `[..., (K / 32) * 36]` (`ui8`, K a multiple of 32). A sandwich
    norm's chain of norms, adds and scales and the next norm's quantization,
    or an encoder block's bias, residual, GELU and layer norm around its
    half-precision products, which `convert-ggml-to-hip` gathers from the ops
    that compute them.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Variadic<Hip_TensorOrMemRef>:$rows,
    Variadic<Hip_TensorOrMemRef>:$vectors,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$K,
    I64Attr:$registers,
    DenseI32ArrayAttr:$code
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $rows `:` type($rows) `)`
    (`vectors` `(` $vectors^ `:` type($vectors) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMatmulOp : Hip_DpsOp_AutoReifyInfer<"kquant_matmul"> {
  let summary = "Matrix multiplication by packed weights";
  let description = [{
    `output[..., M, N] = activation[..., M, K] * weights^T` with F32
    activation and output and `packed_weights` the `[N, K]` matrix in
    `format` ("q4_k", "q8_0", "iq4_xs", ...), never materialized densely. The
    activation is quantized to Q8_1 on the way.

    Example:
    ```mlir
    hip.kquant_matmul(%ctx) ins(%x, %w : memref<1x1x4x3072xf32, 1>,
                                         memref<1327104xui8, 1>)
        outs(%y : memref<1x1x4x768xf32, 1>)
        {K = 3072 : i64, N = 768 : i64, format = "q4_k"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$activation,
    Hip_TensorOrMemRef:$packed_weights,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    I64Attr:$N,
    StrAttr:$format
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $activation `,` $packed_weights `:`
    type($activation) `,` type($packed_weights) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMatmulQ8_1Op :
    Hip_DpsOp_AutoReifyInferQ8Out<"kquant_matmul_q8_1",
                                  [AttrSizedOperandSegments]> {
  let summary = "Packed-weight matrix multiplication of a Q8_1 activation";
  let description = [{
    `hip.kquant_matmul` of an activation already in Q8_1
    (`[..., M, (K / 32) * 36]`, from `hip.quantize_q8_1` or
    `hip.skip_rms_norm_q8_1`). The leading dimensions are 1. The product
    reads `packed_weights`' rows `row_offset` to `row_offset + N` (a part of a
    fused projection's weight); the weight holds whole rows of K values.
    `activation_values`, optional, is the activation's F32 values: a prompt's
    rows (more than `kquant::kQuantizedOutputRows`) are read from them, the
    way hip.kquant_matmul reads them, and the Q8_1 activation is then not
    read (its producer may leave it unwritten).

    With `quantized_output` (`[..., (N / 32) * 36]` `ui8`, N a multiple of
    32) the output is also written in Q8_1, as `hip.quantize_q8_1` of it
    would make it (its `input_activation` `output_activation`: "none" or
    "relu_sqr"); the F32 output is still written, as the decode kernels'
    staging. With `quantized_rows` positive, only an output of at most that
    many rows is quantized (its readers read a prompt's F32 rows).

    Example:
    ```mlir
    hip.kquant_matmul_q8_1(%ctx) ins(%q, %w : memref<1x1x4x3456xui8, 1>,
                                             memref<1327104xui8, 1>)
        outs(%y : memref<1x1x4x768xf32, 1>)
        {K = 3072 : i64, N = 768 : i64, format = "q4_k"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Hip_TensorOrMemRef:$packed_weights,
    Optional<Hip_TensorOrMemRef>:$activation_values,
    Hip_TensorOrMemRef:$output,
    Optional<Hip_TensorOrMemRef>:$quantized_output,
    I64Attr:$K,
    I64Attr:$N,
    StrAttr:$format,
    DefaultValuedAttr<I64Attr, "0">:$row_offset,
    DefaultValuedStrAttr<StrAttr, "none">:$output_activation,
    DefaultValuedAttr<I64Attr, "0">:$quantized_rows
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $packed_weights `:`
    type($quantized_activation) `,` type($packed_weights) `)`
    (`values` `(` $activation_values^ `:` type($activation_values) `)`)?
    `outs` `(` $output `:` type($output) `)`
    (`quantized` `(` $quantized_output^ `:` type($quantized_output) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMatmulQ8_1PartsOp
    : Hip_DpsOp_AutoReify<"kquant_matmul_q8_1_parts",
                          [AttrSizedOperandSegments]> {
  let summary = "Several packed projections of one Q8_1 activation";
  let description = [{
    `hip.kquant_matmul_q8_1` of one activation by up to four weights of one
    format and K, each part `p` its weight's rows `row_offsets[p]` to
    `row_offsets[p] + Ns[p]` into `outputs[p]`: a layer's projections of the
    same input (query, key and value; the parts of a fused projection), one
    launch for a single row.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Variadic<Hip_TensorOrMemRef>:$packed_weights,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$K,
    StrAttr:$format,
    DenseI64ArrayAttr:$Ns,
    DenseI64ArrayAttr:$row_offsets
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $packed_weights `:`
    type($quantized_activation) `,` type($packed_weights) `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantSwigluQ8_1Op :
    Hip_DpsOp_AutoReifyInferQ8Out<"kquant_swiglu_q8_1"> {
  let summary = "Gate and up packed projections of a Q8_1 activation, gated";
  let description = [{
    Projects one rank-4 Q8_1 activation by `gate_weights` and `up_weights`
    (each `[N, K]`; one format for both, or "q4_k" with "q6_k") and returns
    `activation(gate) * up` as F32 `[D0, D1, M, N]`: a feed-forward block's
    first half in one call. The leading dimensions are 1. `activation` is
    "silu" (SwiGLU, `gate * sigmoid(gate)`) or "gelu_tanh" (GEGLU, hip.gelu's
    tanh approximation). Each weight's rows are read from `gate_row_offset`
    and `up_row_offset` (gate and up halves of one fused weight).
    With `quantized_output` (`[..., (N / 32) * 36]` `ui8`, N a multiple of
    32) the output is also written in Q8_1, as `hip.quantize_q8_1` of it
    would make it; the F32 output is still written, as the decode kernels'
    staging. With `quantized_rows` positive, only an output of at most that
    many rows is quantized (its readers read a prompt's F32 rows).

    Example:
    ```mlir
    hip.kquant_swiglu_q8_1(%ctx)
        ins(%q, %gate, %up : memref<1x1x4x3456xui8, 1>,
            memref<4644864xui8, 1>, memref<4644864xui8, 1>)
        outs(%y : memref<1x1x4x8192xf32, 1>)
        {K = 3072 : i64, N = 8192 : i64, gate_format = "q4_k",
         up_format = "q4_k"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Hip_TensorOrMemRef:$gate_weights,
    Hip_TensorOrMemRef:$up_weights,
    Hip_TensorOrMemRef:$output,
    Optional<Hip_TensorOrMemRef>:$quantized_output,
    I64Attr:$K,
    I64Attr:$N,
    StrAttr:$gate_format,
    StrAttr:$up_format,
    DefaultValuedAttr<StrAttr, "\"silu\"">:$activation,
    DefaultValuedAttr<I64Attr, "0">:$gate_row_offset,
    DefaultValuedAttr<I64Attr, "0">:$up_row_offset,
    DefaultValuedAttr<I64Attr, "0">:$quantized_rows
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $gate_weights `,`
    $up_weights `:` type($quantized_activation) `,` type($gate_weights) `,`
    type($up_weights) `)` `outs` `(` $output `:` type($output) `)`
    (`quantized` `(` $quantized_output^ `:` type($quantized_output) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SsmScanOp : Hip_DpsOp_AutoReify<"ssm_scan", [AttrSizedOperandSegments]> {
  let summary = "GGML's selective state-space scan, one decay per head";
  let description = [{
    GGML's SSM_SCAN (Mamba-2) on F32 operands in GGML's layouts reversed:
    `states` `[rows, H, D, S]`, of which sequence b continues row `ids[b]`
    (`ids` i32 `[1, 1, 1, B]`); `x` `[B, T, H, D]`, `dt` `[1, B, T, H]`, `a`
    `[1, 1, H, 1]`, `b` and `c` `[B, T, G, S]`, H a multiple of G. Per token
    the state is `state * exp(dt' a) + B x dt'` (dt' = softplus(dt)) and the
    output its dot with C. `outputs[0]` `[1, 1, 1, B*T*H*D + B*H*D*S]` packs
    the outputs `[B, T, H, D]` and then the final states `[B, H, D, S]`, as
    GGML's result does with one snapshot; with `outputs[1]` (F32, B*H*D*S
    values: a cache of B rows) the final states go there instead. That may be
    `states`' buffer only when every sequence continues its own row
    (`ids[b] == b`): a row is read before its own sequence writes it, but
    another sequence's write may come first.
    `skip` (optional F32, one value a head; Mamba-2's D) adds skip[h] * x to
    each output; `dt_bias` (optional F32, one value a head) is added to dt
    before its softplus. `x`, `b` and `c` may be strided along their sequences and
    tokens (Mamba-2's xBC columns of one packed row): their heads (groups) and
    values dense within a token.

    ```mlir
    hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids : ...)
        outs(%out : memref<1x1x1x?xf32, 1>)
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$states,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$dt,
    Hip_TensorOrMemRef:$a,
    Hip_TensorOrMemRef:$b,
    Hip_TensorOrMemRef:$c,
    Hip_TensorOrMemRef:$ids,
    Optional<Hip_TensorOrMemRef>:$skip,
    Optional<Hip_TensorOrMemRef>:$dt_bias,
    Variadic<Hip_TensorOrMemRef>:$outputs
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $states `,` $x `,` $dt `,` $a `,` $b `,` $c `,`
    $ids `:` type($states) `,` type($x) `,` type($dt) `,` type($a) `,`
    type($b) `,` type($c) `,` type($ids) `)`
    (`skip` `(` $skip^ `:` type($skip) `)`)?
    (`dt_bias` `(` $dt_bias^ `:` type($dt_bias) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMulMatIdQ8_1Op :
    Hip_DpsOp_AutoReifyInferQ8Out<"kquant_mul_mat_id_q8_1",
                                  [AttrSizedOperandSegments]> {
  let summary = "Expert-indexed packed products of Q8_1 activations";
  let description = [{
    A mixture of experts' products: `packed_weights` holds `expert_count`
    matrices `[N, K]` of one format one after another (`[E, N, K]`), and
    `expert_ids` `[1, 1, T, S]` (i32) chooses an expert per route of each
    token. Route `s` of token `t` multiplies Q8_1 activation row
    `(t, s % R)` of `quantized_activation` `[1, T, R, (K / 32) * 36]` by
    its expert's matrix into F32 `output` `[1, T, S, N]`; `S` is a multiple
    of `R` (one activation for every route, or one for each). `bias`,
    optional F32 with `E * N` elements, adds each expert's row to its
    products (GGML's ADD_ID). An expert id out of range sets the runtime's
    error flag.
    With `quantized_output` (`[..., (N / 32) * 36]` `ui8`, N a multiple of
    32) the output is also written in Q8_1, as `hip.quantize_q8_1` of it
    would make it (its `input_activation` `output_activation`:
    "none" or "relu_sqr"); the F32 output is still written, as the decode kernels'
    staging. With `quantized_rows` positive, only an output of at most that
    many rows is quantized (its readers read a prompt's F32 rows).

    Example:
    ```mlir
    hip.kquant_mul_mat_id_q8_1(%ctx)
        ins(%q, %w, %ids : memref<1x4x1x576xui8, 1>,
            memref<9437184xui8, 1>, memref<1x1x4x8xi32, 1>)
        outs(%y : memref<1x4x8x768xf32, 1>)
        {K = 2048 : i64, N = 768 : i64, expert_count = 128 : i64,
         format = "q4_k"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Hip_TensorOrMemRef:$packed_weights,
    Hip_TensorOrMemRef:$expert_ids,
    Optional<Hip_TensorOrMemRef>:$bias,
    Hip_TensorOrMemRef:$output,
    Optional<Hip_TensorOrMemRef>:$quantized_output,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$expert_count,
    StrAttr:$format,
    DefaultValuedStrAttr<StrAttr, "none">:$output_activation,
    DefaultValuedAttr<I64Attr, "0">:$quantized_rows
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $packed_weights `,`
    $expert_ids `:` type($quantized_activation) `,` type($packed_weights) `,`
    type($expert_ids) `)` (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $output `:` type($output) `)`
    (`quantized` `(` $quantized_output^ `:` type($quantized_output) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMulMatIdSwigluQ8_1Op :
    Hip_DpsOp_AutoReifyInferQ8Out<"kquant_mul_mat_id_swiglu_q8_1",
                                  [AttrSizedOperandSegments]> {
  let summary = "Expert-indexed gate and up packed projections, SwiGLU";
  let description = [{
    `hip.kquant_mul_mat_id_q8_1` by an expert's gate and up matrices
    (`gate_weights`, `up_weights`, each `[E, N, K]`; one format for both, or
    "q4_k" with "q6_k") of
    the same route, returning `(gate * sigmoid(gate)) * up` as F32
    `[1, T, S, N]`: an expert feed-forward block's first half in one call.
    `gate_bias` and `up_bias`, optional F32 with `E * N` elements, add each
    expert's rows to its projections first (GGML's ADD_ID), and
    `activation_alpha`, `activation_beta` and `swiglu_limit` select
    `hip.swiglu`'s clamped form (GGML's SWIGLU_OAI) as they do there;
    `activation` "gelu_tanh" GEGLU instead (GELU's tanh form of the gate). With
    `expert_rows` (0: N) the weights are one fused gate-up weight `[E,
    expert_rows, K]`: the gate's N rows of an expert from `gate_row_offset`,
    the up's from `up_row_offset` (no biases then).
    With `quantized_output` (`[..., (N / 32) * 36]` `ui8`, N a multiple of
    32) the output is also written in Q8_1, as `hip.quantize_q8_1` of it
    would make it; the F32 output is still written, as the decode kernels'
    staging. With `quantized_rows` positive, only an output of at most that
    many rows is quantized (its readers read a prompt's F32 rows).
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Hip_TensorOrMemRef:$gate_weights,
    Hip_TensorOrMemRef:$up_weights,
    Hip_TensorOrMemRef:$expert_ids,
    Optional<Hip_TensorOrMemRef>:$gate_bias,
    Optional<Hip_TensorOrMemRef>:$up_bias,
    Hip_TensorOrMemRef:$output,
    Optional<Hip_TensorOrMemRef>:$quantized_output,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$expert_count,
    StrAttr:$gate_format,
    StrAttr:$up_format,
    DefaultValuedAttr<F32Attr, "1.0f">:$activation_alpha,
    DefaultValuedAttr<F32Attr, "0.0f">:$activation_beta,
    DefaultValuedAttr<F32Attr, "0.0f">:$swiglu_limit,
    DefaultValuedAttr<I64Attr, "0">:$quantized_rows,
    DefaultValuedStrAttr<StrAttr, "silu">:$activation,
    DefaultValuedAttr<I64Attr, "0">:$expert_rows,
    DefaultValuedAttr<I64Attr, "0">:$gate_row_offset,
    DefaultValuedAttr<I64Attr, "0">:$up_row_offset
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $gate_weights `,`
    $up_weights `,` $expert_ids `:` type($quantized_activation) `,`
    type($gate_weights) `,` type($up_weights) `,` type($expert_ids) `)`
    (`gate_bias` `(` $gate_bias^ `:` type($gate_bias) `)`)?
    (`up_bias` `(` $up_bias^ `:` type($up_bias) `)`)?
    `outs` `(` $output `:` type($output) `)`
    (`quantized` `(` $quantized_output^ `:` type($quantized_output) `)`)?
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantMulMatIdWeightedSumQ8_1Op :
    Hip_DpsOp_AutoReifyInfer<"kquant_mul_mat_id_weighted_sum_q8_1", "Output",
                             [AttrSizedOperandSegments]> {
  let summary = "Expert-indexed packed projections summed by route weights";
  let description = [{
    Each token's routes (`quantized_activation` `[1, T, S, (K / 32) * 36]`,
    a row per route) by their experts' matrices (`[E, N, K]`), each times its
    `route_weights` `[1, 1, T, S]` (f32), added in route order into F32
    `output` `[1, 1, T, N]`: an expert feed-forward block's second half and
    the experts' combination in one call. The order of the additions is part
    of the operation: it is GGML's. `bias`, optional F32 with `E * N`
    elements, adds each expert's row to its projections before their weights
    (GGML's ADD_ID). `addend`, optional F32 shaped as `output`, is added to
    the sum, times the sigmoid of its token's `addend_gate` (F32, one value a
    token, `[1, 1, T, 1]`) when there is one: a shared expert's output and
    its gate, rounded as GGML's MUL then ADD. With `shared_activation` (Q8_1
    `[1, 1, T, (shared_k / 32) * 36]`) and `shared_weights` (`[N, shared_k]`
    in `shared_format`) instead of `addend`, the addend is their product
    (hip.kquant_matmul_q8_1's): a shared expert's down projection, made by
    the weighted sum. `expert_scale`, optional F32 of E values, multiplies
    each route's weight by its expert's (GGML's MUL of the scales gathered by
    the expert ids and the weights) before it weights the route.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$quantized_activation,
    Hip_TensorOrMemRef:$packed_weights,
    Hip_TensorOrMemRef:$expert_ids,
    Hip_TensorOrMemRef:$route_weights,
    Optional<Hip_TensorOrMemRef>:$bias,
    Optional<Hip_TensorOrMemRef>:$addend,
    Optional<Hip_TensorOrMemRef>:$addend_gate,
    Optional<Hip_TensorOrMemRef>:$shared_activation,
    Optional<Hip_TensorOrMemRef>:$shared_weights,
    Optional<Hip_TensorOrMemRef>:$expert_scale,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    I64Attr:$N,
    I64Attr:$expert_count,
    StrAttr:$format,
    DefaultValuedAttr<I64Attr, "0">:$shared_k,
    DefaultValuedStrAttr<StrAttr, "none">:$shared_format
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $quantized_activation `,` $packed_weights `,`
    $expert_ids `,` $route_weights `:` type($quantized_activation) `,`
    type($packed_weights) `,` type($expert_ids) `,` type($route_weights) `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    (`addend` `(` $addend^ `:` type($addend) `)`)?
    (`addend_gate` `(` $addend_gate^ `:` type($addend_gate) `)`)?
    (`shared` `(` $shared_activation^ `,` $shared_weights `:`
     type($shared_activation) `,` type($shared_weights) `)`)?
    (`expert_scale` `(` $expert_scale^ `:` type($expert_scale) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_KQuantGetRowsOp : Hip_DpsOp_AutoReify<"kquant_get_rows"> {
  let summary = "Rows of a packed table, decoded";
  let description = [{
    GGML's GET_ROWS of a packed table: `table`, the bytes of `N` rows of
    `K` values in `format`'s blocks, and I32 `indices` (any shape, each
    below `N`); `output` F32 `[..., K]` holds row `indices[i]` as its row i,
    its leading dimensions as many rows as `indices` has elements. An index
    out of range sets the run's error flag.

    ```mlir
    hip.kquant_get_rows(%ctx) ins(%table, %ids : memref<2176000xui8, 1>,
                                  memref<96xi32, 1>)
        outs(%rows : memref<1x1x96x256xf32, 1>)
        {K = 256 : i64, N = 8000 : i64, format = "q8_0"}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$table,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$output,
    I64Attr:$K,
    I64Attr:$N,
    StrAttr:$format
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $table `,` $indices `:` type($table) `,`
    type($indices) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_PrefetchOp : Hip_Op<"prefetch",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     AttrSizedOperandSegments]> {
  let summary = "A buffer's bytes read into the last-level cache, aside";
  let description = [{
    Reads `bytes` bytes of `source` from byte `offset` (at most to its end)
    on a side stream, after the work before it and with nothing waiting on
    it: a projection's weights brought into the last-level cache while the
    work before the projection leaves the memory idle. `competing_bytes`,
    when given, is what that work streams itself (an attention's cache):
    more than the cache holds and the prefetch is dropped, as the stream
    would evict it. `rows`, when given, is the projection's activation rows:
    more than a decode step's few and the prefetch is dropped (a prompt's
    work in between is not latency-bound). GGML conversion supplies a
    read-only buffer. Its effects keep it in place: it reads `source` and
    writes nothing a result shows.

    Example:
    ```mlir
    hip.prefetch(%ctx) %w : memref<9437184xui8, 1>
        competing(%kv) {bytes = 4194304 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    AnyMemRef:$source,
    Optional<I64>:$competing_bytes,
    Optional<I64>:$rows,
    I64Attr:$bytes,
    DefaultValuedAttr<I64Attr, "0">:$offset
  );
  let assemblyFormat = [{
    `(` $ctx `)` $source `:` type($source)
    (`competing` `(` $competing_bytes^ `)`)? (`rows` `(` $rows^ `)`)?
    attr-dict
  }];
}

def Hip_GatedDeltaNetGgmlOp : Hip_DpsOp_AutoReify<"gated_delta_net_ggml"> {
  let summary = "GGML's gated delta rule, with the states it keeps";
  let description = [{
    GGML's GATED_DELTA_NET on F32 `query` and `key` `[B, T, Hk, D]`,
    `value` `[B, T, Hv, D]`, `gate` and `beta` `[B, T, Hv, 1]` and the
    initial `state` `[B, Hv, D, D]` (row v of a head the state of value
    channel v): per value head h (query and key head h mod Hk), for each
    token, S = exp(gate) S; S[v] += k beta (v - S[v] . k); out[v] =
    S[v] . q / sqrt(D). `output` `[1, 1, B * T + snapshots * B * D, Hv * D]`
    holds the attention and then the state after each of the last
    `snapshots` tokens, the newest first; slots past the step's tokens are
    not written. `D` is 32, 64, 128 or 256.

    ```mlir
    hip.gated_delta_net_ggml(%ctx)
        ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>, ...)
        outs(%out : memref<1x1x?x4096xf32, 1>) {snapshots = 4 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$key,
    Hip_TensorOrMemRef:$value,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$beta,
    Hip_TensorOrMemRef:$state,
    Hip_TensorOrMemRef:$output,
    I64Attr:$snapshots
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `,` $key `,` $value `,` $gate `,` $beta `,`
    $state `:` type($query) `,` type($key) `,` type($value) `,` type($gate)
    `,` type($beta) `,` type($state) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_GatedDeltaNetGgmlPackedOp
    : Hip_DpsOp_AutoReify<"gated_delta_net_ggml_packed"> {
  let summary = "GGML's gated delta rule of one sequence over packed rows";
  let description = [{
    GGML's GATED_DELTA_NET of one sequence as llama.cpp builds it around a
    packed convolution output `qkv` `[1, 1, T, 2 * Hk * D + Hv * D]` (F32;
    q heads, k heads, v heads): q and k normalized as `x / sqrt(sum(x^2) +
    norm_epsilon)`, value head h reading q and k head h mod Hk, the gate
    `exp(a[h] * softplus(alpha[t, h] + dt_bias[h]))` and beta
    `sigmoid(beta[t, h])` (`alpha`, `beta` `[1, 1, T, Hv]`, `dt_bias`, `a`
    Hv values), the state `state` (Hv * D * D, of the cache's slot) updated
    over the step and written to `outputs[1]` (`state`'s type; may be its
    buffer: each thread reads its part before it writes it), and the
    attention rows `[T, Hv * D]` from the start of `outputs[0]`, whose rows
    past them are left as they are. The output is scaled by 1 / sqrt(D).
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$qkv,
    Hip_TensorOrMemRef:$alpha,
    Hip_TensorOrMemRef:$beta,
    Hip_TensorOrMemRef:$dt_bias,
    Hip_TensorOrMemRef:$a,
    Hip_TensorOrMemRef:$state,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$heads_qk,
    I64Attr:$heads_v,
    I64Attr:$head_size,
    F32Attr:$norm_epsilon
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $qkv `,` $alpha `,` $beta `,` $dt_bias `,` $a `,`
    $state `:` type($qkv) `,` type($alpha) `,` type($beta) `,`
    type($dt_bias) `,` type($a) `,` type($state) `)`
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SsmConvGgmlCacheOp : Hip_DpsOp_AutoReify<"ssm_conv_ggml_cache",
                                                [AttrSizedOperandSegments]> {
  let summary = "GGML's SSM_CONV of one sequence, its state kept in a cache";
  let description = [{
    A depthwise causal convolution over tokens of F32 `x` `[1, 1, T, C]`
    (token-major), channel c's taps `weights` `[C, K]` (row-major) and its
    carried K - 1 columns in `state` (`C * (K - 1)` F32 values, channel
    after channel): with `sx[c]` the carried columns then the step's,
    `outputs[0][t, c] = act(sum_k sx[c][t + k] * weights[c][k] + bias[c])`
    (`bias`, optional F32 `[C]`, as GGML's ADD after the convolution;
    `activation` "silu": `v / (1 + exp(-v))`, or "none"), and `outputs[1]`, the state's
    new value (`state`'s shape), `sx[c]`'s last K - 1 columns. `outputs[1]`
    may be `state`'s buffer: each channel's columns are read before they are
    written, by the thread that writes them. GGML's concatenation, SSM_CONV
    and copy of the new columns into the cache, in one.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$x,
    Hip_TensorOrMemRef:$weights,
    Hip_TensorOrMemRef:$state,
    Optional<Hip_TensorOrMemRef>:$bias,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$kernel_size,
    DefaultValuedStrAttr<StrAttr, "none">:$activation
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $x `,` $weights `,` $state `:` type($x) `,`
    type($weights) `,` type($state) `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SetRowsOp : Hip_DpsOp_AutoReify<"set_rows", [AttrSizedOperandSegments]> {
  let summary = "Rows written into a state at row indices, made ready first";
  let description = [{
    GGML's SET_ROWS of F32 rows: row t of `rows` `[T, W]` into row
    `indices[t]` (`[T]` or `[T, 1]`, i32 or i64) of `output` `[C, W]`
    (f16 or f32), rounded to its type; `output` is `destination` with the
    rows written (the same buffer when bufferization donates it, a copy
    otherwise). A row index out of `[0, C)` writes nothing. Each row is first
    made ready as hip.head_norm_rope makes it (scale one): its heads
    RMS-normalized by `norm` and rotated by `cos` and `sin`, when given.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$rows,
    Hip_TensorOrMemRef:$indices,
    Hip_TensorOrMemRef:$destination,
    Optional<Hip_TensorOrMemRef>:$cos,
    Optional<Hip_TensorOrMemRef>:$sin,
    Optional<Hip_TensorOrMemRef>:$norm,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$interleaved,
    DefaultValuedAttr<I64Attr, "1">:$rope_heads,
    DefaultValuedAttr<I64Attr, "0">:$rotary_dim,
    DefaultValuedAttr<F32Attr, "0.0f">:$epsilon
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $rows `,` $indices `,` $destination `:`
    type($rows) `,` type($indices) `,` type($destination) `)`
    (`cos` `(` $cos^ `:` type($cos) `)`)?
    (`sin` `(` $sin^ `:` type($sin) `)`)?
    (`norm` `(` $norm^ `:` type($norm) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_HeadNormRopeOp :
    Hip_DpsOp_AutoReify<"head_norm_rope", [AttrSizedOperandSegments]> {
  let summary = "Attention heads RMS-normalized, rotated and scaled";
  let description = [{
    Each row of F32 `rows` `[T, W]` taken head by head into F32 `output`
    `[T, W]`: with `norm` (F32 `[D]`), each head of D values RMS-normalized
    (`epsilon`) and multiplied by it, as GGML's RMS_NORM then MUL; with `cos`
    and `sin` (F32 `[.., T, R / 2]`) each of the row's `rope_heads` heads
    rotated as hip.rope rotates it - its first R values paired, adjacent
    when `interleaved`, R / 2 apart otherwise - after the norm (a rotated
    head is then the normalized one); then times `scale`. A query's
    preparation for attention in one pass.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$rows,
    Optional<Hip_TensorOrMemRef>:$cos,
    Optional<Hip_TensorOrMemRef>:$sin,
    Optional<Hip_TensorOrMemRef>:$norm,
    Hip_TensorOrMemRef:$output,
    DefaultValuedAttr<I64Attr, "0">:$interleaved,
    DefaultValuedAttr<I64Attr, "1">:$rope_heads,
    DefaultValuedAttr<I64Attr, "0">:$rotary_dim,
    DefaultValuedAttr<F32Attr, "0.0f">:$epsilon,
    DefaultValuedAttr<F32Attr, "1.0f">:$scale
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $rows `:` type($rows) `)`
    (`cos` `(` $cos^ `:` type($cos) `)`)?
    (`sin` `(` $sin^ `:` type($sin) `)`)?
    (`norm` `(` $norm^ `:` type($norm) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_GatedDeltaNetGgmlCacheOp
    : Hip_DpsOp_AutoReify<"gated_delta_net_ggml_cache",
                          [AttrSizedOperandSegments]> {
  let summary = "GGML's gated delta rule, its states kept in a cache";
  let description = [{
    `hip.gated_delta_net_ggml`, the states written into `outputs[1]`, an F32
    cache, instead of after the attention in `outputs[0]` (whose rows past
    the attention are left as they are): the state after the step's last
    token but n at element `first_element + n * slot_stride`, a sequence's
    `Hv * D * D` after the one before, for n below `snapshots`; the rest of
    the cache is what it was: `outputs[1]`'s, or, given, `cache`'s (copied
    unless it is `outputs[1]`'s buffer, as a state updated in place is). It
    is GGML's copy of the snapshots into the cache's slots, done as the
    kernel goes: a state written in place is read by the threads that write
    it before they do.

    ```mlir
    hip.gated_delta_net_ggml_cache(%ctx)
        ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>, ...)
        outs(%out, %cache : memref<1x1x?x4096xf32, 1>,
             memref<1x1x16x524288xf32, 1>)
        {snapshots = 16 : i64, first_element = 0 : i64,
         slot_stride = 524288 : i64}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$key,
    Hip_TensorOrMemRef:$value,
    Hip_TensorOrMemRef:$gate,
    Hip_TensorOrMemRef:$beta,
    Hip_TensorOrMemRef:$state,
    Optional<Hip_TensorOrMemRef>:$cache,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$snapshots,
    I64Attr:$first_element,
    I64Attr:$slot_stride
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `,` $key `,` $value `,` $gate `,` $beta `,`
    $state `:` type($query) `,` type($key) `,` type($value) `,` type($gate)
    `,` type($beta) `,` type($state) `)`
    (`cache` `(` $cache^ `:` type($cache) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_LightningIndexerOp : Hip_DpsOp_AutoReify<"lightning_indexer"> {
  let summary = "Sparse attention's indexer scores, one stream";
  let description = [{
    GGML's LIGHTNING_INDEXER of one stream: `output` `[1, 1, T, N]` F32,
    token t's score of key n the sum over the heads h of `weights[t, h]`
    times the rectified dot product of `q[t, h, :]` and `k[n, :]`, plus
    `mask[t, n]` (`mask` `[1, 1, T or 1, N]`, f16 or f32; one row serves all
    tokens). `q` `[1, T, H, D]` and `weights` `[1, 1, T, H]` are F32, `k`
    `[1, N, 1, D]` f16 or f32.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$q,
    Hip_TensorOrMemRef:$k,
    Hip_TensorOrMemRef:$weights,
    Hip_TensorOrMemRef:$mask,
    Hip_TensorOrMemRef:$output
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $q `,` $k `,` $weights `,` $mask `:` type($q) `,`
    type($k) `,` type($weights) `,` type($mask) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_SelectTopKOp : Hip_DpsOp_AutoReify<"select_top_k"> {
  let summary = "Each row's k largest elements' indices, in no order";
  let description = [{
    GGML's TOP_K: per row of F32 `input` `[..., N]`, the I32 indices of its
    k largest elements into `output` `[..., k]` (k <= N), in no particular
    order; of elements equal to the k-th largest, which are taken is
    unspecified.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$input,
    Hip_TensorOrMemRef:$output
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $input `:` type($input) `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_TopKMaskOp : Hip_DpsOp_AutoReify<"top_k_mask",
                                         [AttrSizedOperandSegments]> {
  let summary = "An attention mask that keeps only the picked cells";
  let description = [{
    GGML's TOP_K_MASK over R rows of N cells: row r of `output` `[R, N]` is
    minus infinity but at the cells it keeps, which hold `mask`'s (`[1, N]`
    or `[R, N]`, the output's element type). Row r keeps the cells of its
    picks `top_k` `[R, P]` (i32) - a pick p in [0, Q) whose `score[r, p]`
    (`[R, Q]` F32, optional) is above minus infinity; its cell p, or with
    `blocks` `[Q, L]` (i32) the cells `blocks[p, 0..L)` - and its `extra`
    `[R, E]` (i32, optional) cells. Q is the blocks' count, else the
    scores', else N. A cell outside [0, N) is kept nowhere.
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$mask,
    Hip_TensorOrMemRef:$top_k,
    Optional<Hip_TensorOrMemRef>:$score,
    Optional<Hip_TensorOrMemRef>:$blocks,
    Optional<Hip_TensorOrMemRef>:$extra,
    Hip_TensorOrMemRef:$output
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $mask `,` $top_k `:` type($mask) `,` type($top_k) `)`
    (`score` `(` $score^ `:` type($score) `)`)?
    (`blocks` `(` $blocks^ `:` type($blocks) `)`)?
    (`extra` `(` $extra^ `:` type($extra) `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_MoeRouteOp : Hip_DpsOp_AutoReify<"moe_route",
                                         [AttrSizedOperandSegments]> {
  let summary = "A mixture of experts' routing: gate, top-k, weights";
  let description = [{
    For each row of F32 router `logits` `[..., E]`: gate them (`gate`
    "softmax": a softmax over the experts; "sigmoid": each logit's sigmoid,
    selected by the sigmoid plus `bias` `[E]` (F32, required) and weighted by
    the sigmoid alone; "none": the logits), select the `k`
    largest in descending order (ties to the lower expert) into i32
    `outputs[1]` `[..., k]`, and their weights into F32 `outputs[0]`
    `[..., k]`: divided by `max(sum, denominator_floor)` when the floor is
    positive (with `additive_floor`, by `sum + denominator_floor`), or a
    softmax over them (`delayed_softmax`, gate "none"), times `scale`. `E` is
    at most 512 and `k` at most 32 (`include/hip/moe_route_abi.h`).

    Example:
    ```mlir
    hip.moe_route(%ctx) ins(%logits : memref<1x1x4x128xf32, 1>)
        outs(%w, %ids : memref<1x1x4x8xf32, 1>, memref<1x1x4x8xi32, 1>)
        {k = 8 : i64, gate = "softmax", denominator_floor = 6.1e-05 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$logits,
    Optional<Hip_TensorOrMemRef>:$bias,
    Variadic<Hip_TensorOrMemRef>:$outputs,
    I64Attr:$k,
    StrAttr:$gate,
    F32Attr:$denominator_floor,
    DefaultValuedAttr<BoolAttr, "false">:$delayed_softmax,
    DefaultValuedAttr<F32Attr, "1.0f">:$scale,
    DefaultValuedAttr<BoolAttr, "false">:$additive_floor
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $logits `:` type($logits) `)`
    (`bias` `(` $bias^ `:` type($bias) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_StridedGatherOp : Hip_DpsOp_AutoReify<"strided_gather"> {
  let summary = "A strided read of a buffer, made dense";
  let description = [{
    Element (i0, i1, i2, i3) of the rank-4 `output` is element
    `offset + i0 * strides[0] + i1 * strides[1] + i2 * strides[2] +
    i3 * strides[3]` of `source`, its elements counted from its first in
    row-major order. A view of GGML's that no slice of its storage is
    (windows that overlap, strides that do not nest) reads its storage
    this way. Elements are moved whole, whatever their type.

    ```mlir
    hip.strided_gather(%ctx) ins(%rows : memref<1x1x2x6xf32>)
        offset(%c1) strides(%c0, %c6, %c1, %c1)
        outs(%windows : memref<1x2x2x3xf32>)
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$source,
    Index:$offset,
    Variadic<Index>:$strides,
    Hip_TensorOrMemRef:$output
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $source `:` type($source) `)`
    `offset` `(` $offset `)` `strides` `(` $strides `)`
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

def Hip_TokenMajorGqaOp : Hip_DpsOp_AutoReifyInfer<"token_major_gqa", "Output",
                                                   [AttrSizedOperandSegments]> {
  let summary = "Grouped-query attention over a cached token-major KV state";
  let description = [{
    Attention of F32 `query` `[B, S, H, D]` over F16 `key_cache` `[B, C, G,
    D]` and `value_cache` `[B, C, G, W]` (token-major: a row of `C` holds
    every KV head) under an additive F16 `mask` `[1|B, 1, S, C]`, into F32
    `output` `[B, S, H, Dv]`: the values are the first `Dv` columns of
    `value_cache`'s rows - all of them, or a latent attention's values read
    from its keys' cache. The caches are only read; `H` is a multiple of `G`.
    Unlike `hip.gqa`, which appends to a BNSH cache and masks by sequence
    lengths, the cache is written beforehand (by `hip.scatter_nd`) and the
    mask says which rows each query sees. Only `S` and `C` may be dynamic.
    `D` and `Dv` are one of 40, 64, 72, 80, 96, 112, 128 and 256, or `D` 320
    and `Dv` 256.

    `written_rows`, optional i64 `[1, 1, 1, S]`, are the cache rows the
    preceding update wrote for these queries: the rows past the largest are
    not read. Without it every row is read and the mask excludes the
    unwritten ones.

    `sinks`, optional F32 with `H` elements, are attention sinks (gpt-oss's):
    a logit per query head that joins every query's softmax and attends to
    nothing.

    `max_visible`, an optional index, bounds the finite entries of every mask
    row (GGML's `n_kv_max`, a sparse attention's selection): a bound well
    under `C` has each query read only the rows its mask keeps.

    Example:
    ```mlir
    hip.token_major_gqa(%ctx) ins(%q, %k, %v, %mask : memref<1x?x24x128xf32, 1>,
        memref<1x?x8x128xf16, 1>, memref<1x?x8x128xf16, 1>,
        memref<1x1x?x?xf16, 1>)
        rows(%rows : memref<1x1x1x?xi64, 1>)
        outs(%o : memref<1x?x24x128xf32, 1>) {scale = 0.0883883461 : f32}
    ```
  }];
  let arguments = (ins
    Hip_ContextType:$ctx,
    Hip_TensorOrMemRef:$query,
    Hip_TensorOrMemRef:$key_cache,
    Hip_TensorOrMemRef:$value_cache,
    Hip_TensorOrMemRef:$mask,
    Optional<Hip_TensorOrMemRef>:$sinks,
    Optional<Hip_TensorOrMemRef>:$written_rows,
    Optional<Index>:$max_visible,
    Hip_TensorOrMemRef:$output,
    F32Attr:$scale
  );
  let assemblyFormat = [{
    `(` $ctx `)` `ins` `(` $query `,` $key_cache `,` $value_cache `,` $mask
    `:` type($query) `,` type($key_cache) `,` type($value_cache) `,`
    type($mask) `)`
    (`sinks` `(` $sinks^ `:` type($sinks) `)`)?
    (`rows` `(` $written_rows^ `:` type($written_rows) `)`)?
    (`visible` `(` $max_visible^ `)`)?
    `outs` `(` $output `:` type($output) `)`
    attr-dict (`:` type($result_tensors)^)?
  }];
  let hasVerifier = 1;
}

#endif // HIP_OPS
