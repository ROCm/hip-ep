/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===-- HipPasses.td - HIP pass definitions ----------------*- tablegen -*-===//
//
//===----------------------------------------------------------------------===//

#ifndef HIP_PASSES
#define HIP_PASSES

include "mlir/Pass/PassBase.td"

def HipAddContextArgPass : Pass<"hip-add-context-arg", "mlir::ModuleOp"> {
  let summary = "Insert !hip.context as arg 0 into every func.func";
  let description = [{
    Inserts a !hip.context argument at position 0 into every func.func in
    the module. The OnnxToHip conversion patterns assume that the context
    value is always available as the first function argument.

    Skips functions that already have a !hip.context as argument 0.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::func::FuncDialect"
  ];
}

def SimplifyOnnxPass : Pass<"simplify-onnx", "mlir::ModuleOp"> {
  let summary = "Pre-lowering simplification of ONNX-dialect graphs";
  let description = [{
    Runs a small fixed set of ONNX-dialect rewrites that must complete
    BEFORE convert-onnx-to-hip captures the function signatures as input
    metadata. After the per-op rewrites, drops any function argument
    whose only remaining uses were eliminated by them.

    The pass is pure ONNX-dialect: it does not depend on the HIP dialect
    and is intentionally positioned at the head of the pipeline, BEFORE
    hip-add-context-arg, so it operates in the original ONNX function
    index space and could be reused unchanged by any other frontend.

    Pipeline position:
      simplify-onnx -> hip-add-context-arg -> convert-onnx-to-hip

    Per-op rewrites currently implemented:
      * onnx.CastLike -> onnx.Cast
          CastLike's second operand is a *type donor* whose data is never
          read -- the target dtype is statically known from the result
          type. Rewriting to a plain onnx.Cast lets the shared
          CastConversion pattern in convert-onnx-to-hip do the rest, AND
          frees up any function argument that was wired up only to feed
          that type-donor slot.

    Future-friendly: additional simplifiers (e.g. onnx.EyeLike /
    onnx.RandomNormalLike, which are similar shape/type-donor patterns)
    can be added by writing one `static void simplify<Op>(func::FuncOp)`
    helper in SimplifyOnnx.cpp and calling it from the pass dispatcher,
    between the live-before-rewrite snapshot and the shared
    dead-function-argument sweep.

    Invariants:
      * Arguments that were already dead in the input IR are preserved,
        so the existing "metadata captures the original signature"
        contract asserted by test/lit/Pipeline/module-metadata.mlir
        stays intact.
  }];
  let dependentDialects = [
    "mlir::func::FuncDialect"
  ];
}

def OnnxFp16ComputePass : Pass<"onnx-fp16-compute", "mlir::ModuleOp"> {
  let summary = "Opt-in: run an fp32 ONNX graph's compute in f16 behind casts";
  let description = [{
    Pure ONNX-dialect pass for fp32 graphs, run only when the session asks for
    fp16 precision (provider option `rocmlir_precision` = fp16). One forward
    sweep over each function's top-level ops:

      * onnx.Conv / ConvTranspose / MatMul / Gemm run in f16. Activations are
        cast to f16, constant weights are folded to f16 constants at compile
        time (the kernel accumulates in f32), the result is retyped to f16.
        Conv, ConvTranspose and Gemm need a constant weight; MatMul may also
        multiply two activations.
      * Pointwise and layout ops (Relu, Add, Mul, Sigmoid, Clip, Transpose,
        Reshape, Concat, Pool, Resize, BatchNormalization with constant
        parameters, Div by a constant, ...) join f16 only when an operand is
        already f16, so chains of them keep their activations in f16 and no
        cast pair is emitted between them.
      * Every other op (Softmax, LayerNormalization, Reduce*, Sqrt, Pow, Exp,
        Erf, unknown ops, control flow, the return) is an f32 island: an f16
        operand is cast back to f32 in front of it, once per value.

    Graph inputs and outputs stay f32. A constant with a finite value that does
    not fit in f16 keeps its consumer in f32. The pass does nothing on a module
    that contains a quantization op other than QuantizeLinear / DequantizeLinear
    (DynamicQuantizeLinear, QLinear*, *Integer) or any f16 / bf16 tensor.

    A module with QuantizeLinear / DequantizeLinear (QDQ) ops keeps its int8
    path exactly as it is. Every op that reads a DequantizeLinear result,
    every op that writes a QuantizeLinear input (layout ops in between
    included) and the Q / DQ ops themselves stay f32. The sweep above then
    runs as a dry run on the other ops. The ops between the pinned ones form
    float regions (connected through f32 / f16 tensors), and a region is
    converted whole only when the time its f16 ops are estimated to save
    (anchors by a compute / memory roofline, other ops by the bytes they no
    longer move) is at least twice the cost of its casts, and at least 50 us.
    The kept regions must also save at least 2% of the function's estimated
    time, since f16 costs accuracy. A float tail too small to pay for its
    casts or its accuracy cost stays f32.
  }];
  let dependentDialects = [
    "mlir::func::FuncDialect"
  ];
  let statistics = [
    Statistic<"anchorsConverted", "anchors-converted",
              "Conv / ConvTranspose / MatMul / Gemm ops run in f16">,
    Statistic<"regionsKept", "regions-kept",
              "f16 regions kept in a module with QDQ ops">,
    Statistic<"regionsSkipped", "regions-skipped",
              "f16 regions left f32 because their casts cost too much">
  ];
}

def ConvertOnnxToHipPass : Pass<"convert-onnx-to-hip", "mlir::ModuleOp"> {
  let summary = "Convert ONNX dialect to HIP dialect (tensor DPS)";
  let description = [{
    Converts ONNX dialect IR (from onnx-mlir) into HIP dialect IR using
    destination-passing style (DPS) with tensor types.

    Transformations:
      1. Constants: onnx.Constant -> hip.constant. The two existing constant
         sweeps remain around compute-op conversion, but neither applies
         storage policy or performs file I/O.
      2. Op mapping: onnx.{MatMul,Transpose,Mul,Softmax} -> hip.* (tensor DPS)
      3. Cleanup: erase onnx.EntryPoint

    Requires hip-add-context-arg to have run first so that !hip.context is
    available as function argument 0.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::tensor::TensorDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::memref::MemRefDialect",
    "mlir::bufferization::BufferizationDialect"
  ];
}

def AssignOpStateSlotsPass
    : Pass<"assign-op-state-slots", "mlir::ModuleOp"> {
  let summary = "Assign one op-state slot per stateful op instance";
  let description = [{
    Identity half of the op-state-slots design
    (docs/design/op-state-slots-design.md). Walks the module in program order
    and gives EACH op implementing `OpStateOpInterface` its own dense slot
    `0..N-1`, stamping `hip.op_state_slot` on the op and recording the total as
    the module attribute `hipdnn.num_op_state_slots`.

    Per-instance is the default: two ops of the same kind get two slots and
    two independent state objects. No per-class deduplication is done here.

    Runs before --convert-hip-to-llvm so the slot is available to the lowering
    (threaded into the op's wrap_* call) and to --generate-op-state-init. A
    no-op (no module attr) when no op implements the interface.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect"
  ];
}

def GenerateOpStateInitPass
    : Pass<"generate-op-state-init", "mlir::ModuleOp"> {
  let summary = "Emit @hipdnn_ep_op_states_init_fn from per-op generateOpStateInit";
  let description = [{
    Construction half of the op-state-slots design
    (docs/design/op-state-slots-design.md). Runs AFTER --assign-op-state-slots
    and BEFORE --convert-hip-to-llvm, while the HIP ops still exist. Emits a
    standalone `llvm.func @hipdnn_ep_op_states_init_fn(!llvm.ptr) -> i32` that:
      1. calls @hipdnn_ep_op_states_alloc(state, N) to size the slot array,
      2. for each stateful op (in slot order) calls the op's
         `generateOpStateInit` (which emits its construct_* call from the op's
         own attributes) and stores the result via @hipdnn_ep_op_state_set.

    --generate-interface later calls this function from inference_init. A no-op
    when `hipdnn.num_op_state_slots` is absent or zero.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::LLVM::LLVMDialect"
  ];
}

def ConvertHipToLLVMPass : Pass<"convert-hip-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert HIP dialect to LLVM dialect";
  let options = [Option<"reportHostScalars", "report-host-scalars", "bool",
                        "false", "Report host-scalar forwarding or rejection">];
  let description = [{
    Lowers HIP dialect operations to LLVM dialect by converting each HIP op
    into calls to the HIP runtime C API (hipCreateHandle, hipblasltMatmul,
    etc.). MemRef operands are unpacked into bare pointers for the C calls.
  }];
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def OptimizeMemRefsPass : Pass<"hip-optimize-memrefs", "mlir::func::FuncOp"> {
  let summary = "Optimize memref buffers to reduce allocation count";
  let description = [{
    Performs liveness-based best-fit buffer reuse on straight-line bufferized
    HIP IR.  Replaces memref.alloc ops with earlier compatible buffers whose
    live ranges have ended, reducing peak memory usage.

    Compatibility rules:
      - Static shapes: any slot whose byte-size is >= the needed allocation
        (same element type and memory space).  A memref.reinterpret_cast is
        inserted when shapes differ.
      - Dynamic shapes: the MemRefType must be identical and every dynamic-size
        operand must be the same SSA value.

    Only single-block functions are optimized; multi-block functions are left
    unchanged.
  }];
  let dependentDialects = [
    "mlir::memref::MemRefDialect"
  ];
}

def RocMlirMaxPoolAsViewsPass
    : Pass<"hip-rocmlir-max-pool-as-views", "mlir::func::FuncOp"> {
  let summary =
      "Spell a channels-last tiling max pool as views and a compare chain";
  let description = [{
    hip.pool reads NCHW, so a max pool over a channels-last tensor arrives as
    transpose [0, 3, 1, 2] -> hip.pool -> transpose [0, 2, 3, 1]. When the
    window tiles the input (strides equal to kernel_shape, the kernel divides
    H and W, no padding or dilation, at most 16 window elements) and the
    tensors are static, non-empty and f16, bf16 or f32, the pass rewrites the
    three ops on the channels-last input: an expand_shape to
    [N, Ho, kh, Wo, kw, C], one unit-stride extract_slice and collapse_shape
    per window offset, and the pool's reduction over those views. The
    reduction starts from the pool's seed (-FLT_MAX stored in the element
    type) and takes each view where hip.less finds it above the running
    value, through hip.where, so it skips a NaN and gives the seed for a
    window of NaN or -inf alone, as hip.pool does. The rocMLIR fusion folds
    those views into the kernel that reads them, so neither transpose, the
    pool nor a copy of a sliced input runs on its own. The pass looks only at
    the top-level block of main_graph and runs before
    hip-fuse-rocmlir-elementwise, which groups the reduction.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def FuseMulReduceSumCountPass
    : Pass<"hip-fuse-mul-reduce-sum-count", "mlir::func::FuncOp"> {
  let summary = "Fuse a masked weighted sum and the count of its valid terms";
  let description = [{
    A product, the mask `cast(less(0, abs(product)))` of its non-zero terms,
    the sum of the product masked by it and the sum of the mask become one
    hip.mul_reduce_sum_count, a single pass over the product's operands that
    writes the sum of the products and the number of non-zero ones. The masked
    product is the product, so no product, abs, compare, cast or masked
    product is written. The pass runs before hip-fuse-rocmlir-elementwise,
    which would take the cast and the masked product into a kernel of its own
    and leave the product, abs and compare to run on their own, and the
    hip.mul that hip-fusion-transform fuses with its sum is not there yet; the
    fusion pattern is in fusion_pattern/mul_reduce_sum_count_fusion.cpp.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def HoistPointwiseOverViewsPass
    : Pass<"hip-hoist-pointwise-over-views", "mlir::func::FuncOp"> {
  let summary = "Move pointwise ops above the views that follow an anchor";
  let description = [{
    A pointwise op that HIP-to-TOSA converts, whose other inputs are constant
    scalars and whose result type is that of its one tensor input, maps each
    element of that input on its own, so it commutes with ops that only move
    elements. The pass looks only at the top-level block of main_graph, the
    block that the anchor fusion plans. When that input is a chain of
    single-use element-move ops (reshapes, transposes, slices) over the
    single-use result of a gemm or convolution anchor, the op is rebuilt on
    the anchor's result and the chain is replayed after it. The anchor fusion
    then takes the op into the kernel's epilogue instead of running it as a
    kernel of its own behind a view it cannot absorb, such as the crop after
    a decomposed ConvTranspose. The op then also computes the elements that
    the chain drops, so the anchor's result may have at most 50% more
    elements than the op's input.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def HoistPointwiseOverUpsamplePass
    : Pass<"hip-hoist-pointwise-over-upsample", "mlir::func::FuncOp"> {
  let summary = "Run a pointwise op before the upsamples that feed it";
  let description = [{
    A nearest-neighbour upsample copies each input element to several output
    positions, so a pointwise op behind it computes each value several times.
    When every tensor operand of the op is either a single element or the
    result of the same upsample (same op, attributes and other operands) of an
    input of one type, and the op is the only reader of those results, the op
    is rebuilt on the upsample inputs and its result is upsampled once:
    `OP(Resize(a), Resize(b))` becomes `Resize(OP(a, b))`, and
    `OP(Resize(a), scalar)` becomes `Resize(OP(a, scalar))`. The op runs on
    fewer elements, and with several upsampled operands all but one upsample
    are removed.

    The upsample is any op that implements `ElementMoveOpInterface`, moves
    elements, and returns more elements than it reads; today that is a
    nearest-mode `hip.resize` to a larger tensor. Linear resizes compute new
    values and are not taken. The op's result type must be the type of its
    upsampled operands, all shapes static; an integer divide or modulo is left
    in place.

    Pipeline placement: in the shared ONNX-to-HIP head, after
    `--convert-onnx-to-hip`, so that on the rocMLIR path the fusion sees the
    op next to the producer of the upsample input.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def RocMlirPreFusionPass
    : Pass<"hip-rocmlir-pre-fusion", "mlir::func::FuncOp"> {
  let summary = "Rewrite main_graph into forms the rocMLIR fusion can take";
  let description = [{
    Applies the pre-fusion patterns to the ops of the top-level block of
    main_graph, the block that the anchor fusion plans, without folding. It
    runs after hip-fuse-rocmlir-elementwise, so a pattern can see which
    pointwise readers are grouped into hip.rocmlir_elementwise modules. The
    patterns:

    - A hip.gather of one constant in-range index, or of a 1-D constant of
      consecutive in-range indices, on static floating-point data becomes a
      tensor.extract_slice of the gathered axis, plus a
      tensor.collapse_shape that drops the axis for a scalar index, when its
      result has one reader that will likely run in a rocMLIR kernel: an
      anchor, a module next to an anchor, a module that the anchor pass makes
      into a kernel of its own (the test of its outlinesAlone), or a fusable
      view whose result in turn has such a reader. A module
      takes each input once, so one op inside it must read the input. The
      fusion absorbs the view into that kernel, so the gather launch goes
      away. A slice that a kernel reads through several readers, or that the
      fusion declines, would become a copy for each HIP reader; a gather with
      an identical sibling is skipped, since CSE would merge the two slices.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def RocMlirPrepareQuantPass
    : Pass<"hip-rocmlir-prepare-quant", "mlir::func::FuncOp"> {
  let summary = "Prepare the quantize trees of main_graph for rocMLIR kernels";
  let description = [{
    First splits each static 4-bit hip.matmul_nbits into hip.unpack_int4, a
    blocked dequantize and a transposed hip.matmul, so the fusion treats it
    as a matmul anchor. Then moves each per-tensor quantize backward through
    the element-move ops that feed it, so those ops run on 8- or 16-bit
    values. Then replaces each QLinearConv and QLinearMatMul whose requantize
    multiplier is below 2^-33 on every channel with a constant of its output
    zero point, and rewrites each QLinearConv and QLinearMatMul with ui8
    weights or a non-zero weight zero point into hip.quant_conv /
    hip.quant_matmul on i8 weights w - offset, a second integer op over a
    filter of the shifted weight zero points zw' (the zw' * window-sum term of
    the zero-point correction), their difference, and the requantize
    epilogue; the constant correction terms go into the i32 bias. Last,
    rebiases each unsigned 8-bit tree that ends in a planned integer anchor
    to signed 8-bit. The order matters: the sinking fixes the final shape of
    each tree, and the rebias then plans the QLinear and dequantized
    convolutions on i8 inputs. Only main_graph is changed.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def FuseRocMlirElementwisePass
    : Pass<"hip-fuse-rocmlir-elementwise", "mlir::func::FuncOp"> {
  let summary = "Group the pointwise ops of main_graph into "
                "hip.rocmlir_elementwise modules";
  let description = [{
    Walks main_graph in block order. From each pointwise op that is in no
    module yet, the pass grows a module through the readers of the module,
    and wraps the module in one hip.rocmlir_elementwise op. A module holds
    the pointwise ops that HIP-to-TOSA converts, transposes, static
    reshapes, dequantizes and quantizes. A module ends
    where an anchor epilogue must end: before an op that broadcasts a module
    value, after a quantize, and at an op whose other input depends on the
    module. A dequantize only starts a module. Broadcasts, slices and
    dynamic reshapes stay outside as module inputs. No input or result is an
    integer wider than 32 bits, no result is rank 0, and a module of views
    alone is not made. Inline scalar constants stay outside as inputs.
    hip-fuse-rocmlir-anchor consumes the modules.
  }];
  let dependentDialects = [
    "mlir::tensor::TensorDialect"
  ];
}

def InlineRocMlirElementwisePass
    : Pass<"hip-inline-rocmlir-elementwise", "mlir::func::FuncOp"> {
  let summary = "Inline every hip.rocmlir_elementwise body back into its "
                "function";
  let description = [{
    Replaces each hip.rocmlir_elementwise op with the ops of its body. With
    hip-fuse-rocmlir-elementwise before it, the function computes what it
    computed before the grouping.
  }];
}

def FuseRocMlirAnchorPass
    : Pass<"hip-fuse-rocmlir-anchor", "mlir::ModuleOp"> {
  let summary = "Outline each convolution, matmul and gemm anchor of "
                "main_graph with its hip.rocmlir_elementwise modules into a "
                "rocMLIR kernel";
  let description = [{
    Plans every kernel first and outlines them after. In block order, each
    anchor takes the modules that read its result as its epilogue, when the
    module keeps the shape of every value it reads from the kernel and reads
    no value that depends on the kernel. A quantized anchor continues through
    the modules that read its quantized results, and writes no float value
    that a dequantize widened. A transpose or static reshape outside any
    module, read from the kernel, is also an epilogue op, and so is a chain
    of single-use reshapes that leads to such a view or to a module. Then each
    anchor takes, as a prologue of an activation operand, a module that only
    the anchor reads. A module with several inputs, or one input and a
    dequantize or quantize, joins only while the anchor reloads its operand
    few times, because the kernel recomputes the module on every reload.
    Every module that no anchor takes is inlined back before the outline, so
    a kernel can still absorb its views and unary ops one by one. A
    QLinearConv, a QLinearMatMul and a convolution of dequantizes become
    integer anchors only when their kernel outlines; a declined op keeps its
    HIP kernel. A module that no anchor takes and that saves a launch stays
    whole and becomes a rock.nongemm kernel. After the outline, a gemm
    kernel whose only result is softmaxed over the last axis merges with that
    softmax and the gemm kernel that reads it as its A operand into one
    attention kernel. Then a
    matmul or gemm kernel whose only result feeds the A operand of the next
    gemm merges into it when the gemm-elementwise-gemm shape gates pass.
    Only main_graph is changed. The pass runs on the module because it adds
    kernel functions next to main_graph and erases the ones a merge leaves
    unused, which a function pass may not do. Run hip-rocmlir-prepare-quant
    and hip-fuse-rocmlir-elementwise before it.
  }];
  let options = [
    Option<"arch", "arch", "std::string", /*default=*/"\"\"",
           "Target GPU architecture, stamped as rock.arch on each outlined "
           "kernel. Empty leaves rock.arch unset.">,
    ListOption<"gemmGemmAccelTypes", "gemm-gemm-accel-types", "std::string",
               "Gemm element types (as printed, e.g. f16) that have matrix "
               "acceleration on the target. Both gemms of a "
               "gemm-elementwise-gemm kernel must read a listed type; an "
               "empty list merges no pair.">,
    Option<"standaloneElementwise", "standalone-elementwise", "bool",
           /*default=*/"true",
           "Outline an elementwise module that no anchor takes as a rocMLIR "
           "kernel of its own. False inlines every such module, so its ops "
           "run as HIP kernels.">,
    Option<"peelMinInputElements", "peel-min-input-elements", "int64_t",
           /*default=*/"8",
           "A transpose at the edge of a standalone elementwise module leaves "
           "the kernel only when its input innermost dimension has at least "
           "this many elements.">,
    Option<"peelMinOutputElements", "peel-min-output-elements", "int64_t",
           /*default=*/"32",
           "A transpose at the edge of a standalone elementwise module leaves "
           "the kernel only when its output innermost dimension has at least "
           "this many elements.">,
    Option<"int4Weights", "int4-weights", "bool", /*default=*/"false",
           "Take the packed-int4 weight dequantize of a 1x1 convolution, or "
           "of the B operand of a matmul or gemm (per column or blocked along "
           "K, signed or unsigned), into its kernel, which then reads the "
           "4-bit weights. rocMLIR packs an i4 operand under only some "
           "perfConfigs, so this needs autotuning, which skips the ones that "
           "fail.">,
    Option<"attention", "attention", "bool", /*default=*/"true",
           "Merge a gemm kernel, the last-axis softmax of its result and the "
           "gemm kernel that reads the softmax into one attention kernel, "
           "when both gemms read a float type in gemm-gemm-accel-types (or "
           "f32 with a score matrix larger than "
           "attention-f32-min-score-bytes) and both head dims are at most "
           "256.">,
    Option<"attentionF32MinScoreBytes", "attention-f32-min-score-bytes",
           "int64_t", /*default=*/"0",
           "f32 attention whose gemms lack matrix acceleration merges only "
           "when its score matrix is strictly larger than this many bytes, "
           "normally the target's L2 cache size. 0 keeps that f32 attention "
           "unmerged; f32 in gemm-gemm-accel-types merges at any size.">,
    Option<"attentionF32MaxHeadDim", "attention-f32-max-head-dim",
           "int64_t", /*default=*/"0",
           "f32 attention whose gemms lack matrix acceleration merges only "
           "when both head dims are at most this many; the merged kernel "
           "spills registers with wider heads. 0 sets no limit; f32 in "
           "gemm-gemm-accel-types is never limited.">
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "mlir::ub::UBDialect"
  ];
}

def FuseROCMlirReportPass
    : Pass<"hip-rocmlir-fusion-report", "mlir::ModuleOp"> {
  let summary = "Write one JSON line per rocMLIR kernel dispatch";
  let description = [{
    Appends a JSON-lines record for every hip.rocmlir dispatch and one record
    per host function to the output file. A kernel record holds the first
    anchor op, the multiset of op names in the kernel, the kernel signature
    and a hash of the kernel body with its symbol name removed. A host record
    holds the multiset of op names left in that function. Two fusion
    pipelines make the same kernels when their records are equal as
    multisets, independent of kernel names and kernel order. The IR is not
    changed.
  }];
  let options = [
    Option<"output", "output", "std::string", /*default=*/"\"-\"",
           "File the records are appended to; '-' writes to stderr.">
  ];
}

def HipFusionTransformPass
    : Pass<"hip-fusion-transform", "mlir::ModuleOp"> {
  let summary = "Rewrite HIP operations into other HIP operations via PDLL "
                "patterns";
  let description = [{
    HIP-to-HIP rewriting at unrestricted arity: one operation may become many,
    many may collapse into one, or a subgraph may be replaced by another.
    Native constraints and rewrites let a pattern fold an operand payload into
    an attribute of the replacement, or decline a match it cannot express.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::tensor::TensorDialect",
    "mlir::pdl::PDLDialect",
    "mlir::pdl_interp::PDLInterpDialect"
  ];
}

def ConvertHipToTosaPass : Pass<"convert-hip-to-tosa", "mlir::func::FuncOp"> {
  let dependentDialects = [
    "mlir::tosa::TosaDialect"
  ];
}

def DecomposeMultiHeadAttentionPass
    : Pass<"hip-decompose-multi-head-attention", "mlir::func::FuncOp"> {
  let summary = "Rewrite static hip.multi_head_attention into two matmuls and a softmax";
  let description = [{
    Replaces a statically shaped hip.multi_head_attention that has separate
    query, key, and value tensors with the graph MIGraphX builds at parse
    time: reshape and transpose into [batch, heads, seq, dim], a query-key
    hip.matmul, a scale hip.mul, hip.miopen.softmax, and a value hip.matmul.

    hip-fuse-rocmlir then outlines each matmul. The softmax stays between
    them, because it is not a pointwise epilogue. The element type must be
    f16 or f32. bf16 is an error in this pass: the runtime kernel receives
    only a byte size and would read bf16 as f16. An f16
    prefill (query sequence longer than one, value head dim matching query,
    padded head dim at most 256) stays on hip.multi_head_attention: wave32
    runs it as flash attention and this pass cannot see the device. The
    prefill-min-scores option lifts that for a large score matrix: an f16
    prefill whose query sequence times key sequence reaches the option is
    split too, so the fusion can merge it into one rocMLIR attention kernel
    instead of the runtime flash kernel. A rank-1 Q, K, and V bias is added
    before the head split, and an i32 key padding mask of [B] lengths or
    [B, Sk] flags becomes an additive mask on the scaled scores, added in
    f32 like the scale (a non-finite mask filter stays on the runtime kernel).
    Packed QKV, an attention bias, other mask forms, past key or value, causal
    masking, dynamic shapes, and any other float type stay on that runtime
    kernel too, and so does an f16 op whose query or value head dim is above
    256, the most the attention merge takes.

    An f16 split casts the scores to f32 directly after the first matmul,
    scales them with an f32 constant and runs the softmax in f32, then casts
    the probabilities to f16 for the second matmul. Merged into one
    rock.attention, that first cast cancels rocMLIR's narrowing of the f32
    accumulator, so the scores stay in fp32 as in the runtime kernel. Without
    the merge the first matmul writes f16 scores, so decompose-f16=false keeps
    every f16 op on the runtime kernel for a caller whose target or settings
    rule that fusion out. f32 is not affected: the runtime kernel cannot run
    it.

    A score tensor [batch, heads, query sequence, key sequence] of more than
    INT32_MAX elements is split only for that merge, which never writes the
    scores to memory: the unmerged matmul, mask, and softmax kernels index
    the score buffer with 32-bit offsets. With decompose-f16=false such an op
    stays on the runtime kernel, f32 included: the runtime kernel rejects
    f32, which is an error instead of a wrapped offset.
  }];
  let options = [
    Option<"prefillMinScores", "prefill-min-scores", "int64_t",
           /*default=*/"0",
           "An f16 prefill (query sequence longer than one, padded head dim at "
           "most 256) is decomposed when its query sequence times its key "
           "sequence is at least this many scores per head. 0 keeps every "
           "f16 prefill on the runtime flash kernel.">,
    Option<"decomposeF16", "decompose-f16", "bool", /*default=*/"true",
           "Decompose f16 attention. False keeps every f16 op on the runtime "
           "kernel, whose scores stay in fp32. Set it false when the "
           "attention fusion will not merge the split, since f16 scores "
           "would overflow in memory. False also keeps an f32 op whose score "
           "tensor has more than INT32_MAX elements.">
  ];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def DecomposeConvTransposePass
    : Pass<"hip-decompose-conv-transpose", "mlir::func::FuncOp"> {
  let summary = "Rewrite hip.conv_transpose into stride-1 hip.conv residues";
  let description = [{
    Splits a transposed convolution into `stride` dense stride-1 forward
    convolutions plus a strided reassembly, following MIOpen's implicit-gemm
    backward-data v4r1 decomposition.

    rocMLIR anchors kernel outlining on gemm / convolution / attention, so a
    `hip.conv_transpose` reaching `convert-hip-to-tosa` leaves the outlined
    region without an anchor and the backend rejects it. Emitting plain
    `hip.conv` ops instead lets the existing rocMLIR fusion and
    `convert-hip-to-tosa` machinery claim the kernel unchanged, with no new
    anchor op and no new TOSA op.

    The per-residue tap selection, spatial flip, and channel swap apply only
    to the filter, so they are constant-folded into fresh `hip.constant`s
    rather than emitted as ops -- TOSA has no strided slice to lower a tap
    stride to. When every residue shares a kernel shape and padding, their
    filters are stacked on the output-channel axis into one convolution whose
    result is viewed as [N, S0, S1, M, Ht0, Ht1] and transposed to
    [N, M, Ht0, S0, Ht1, S1] (DepthToSpace); the anchor fusion folds that
    transpose into the convolution's store. Residues whose tap counts differ
    are zero-padded to the largest count when the padded filters cost at most
    twice the real taps, and then take the same path. A constant bias is tiled
    once per residue into the wide convolution. A single-use `hip.add` of a
    per-channel constant after the op (`Add(y, Reshape(b))`, the exporters'
    form of a bias) folds into that bias the same way, so an activation
    behind it can reach the convolution's epilogue instead of becoming a
    prologue of the next convolution. The other residues stay on one
    convolution each, with the bias, and one strided `tensor.insert_slice`
    each, which bufferizes to a `memref.subview` plus a copy.

    A rank-4 grouped transposed convolution becomes grouped residue
    convolutions with the same `group` (depthwise ones when the group is the
    channel count); the stacked filter keeps a group's residues together and
    its result is viewed as [N, G, S0, S1, M/G, Ht0, Ht1].

    Rank-4 inputs must be statically shaped. A rank-3 input is expanded to
    rank 4 with a unit height so dynamic batch and width stay legal; the
    filter and residue geometry stay static. Grouped, dilated, and
    `stride > kernel` cases, and filters that are not readable at compile
    time, are left for the MIOpen path.

    Before any of that, a transposed convolution that only copies becomes a
    nearest `hip.resize` (asymmetric, floor): rank 4, static shapes, one
    group per channel, `stride == kernel`, no padding, output padding,
    dilation or bias, and a readable filter whose every tap is 1. Each input
    element then fills a `kernel`-sized block of the output. An output beyond
    the resize kernel's limits (an extent above 2^24, more than INT32_MAX rows
    of N * C * H) stays a transposed convolution.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def WinogradConvPass : Pass<"hip-winograd-conv", "mlir::func::FuncOp"> {
  let summary = "Run eligible fp16 3x3 convs as fused Winograd F(2x2, 3x3) kernels";
  let description = [{
    Rewrites a `hip.conv` into a `hip.winograd_conv` when it is fp16, NCHW,
    rank 4 with static shapes, a 3x3 filter that is a model constant, stride
    1, dilation 1, padding 1 on every side and group 1, and when the gate
    (isProfitable) says the Winograd kernel is faster: a channel/spatial-size
    heuristic without the band of large channel counts at small spatial
    sizes, where the tuned rocMLIR conv wins. A conv that reads an upsample,
    transpose, reshape or slice is left alone: a rocMLIR conv reads those as
    views.

    Only convs in the function's entry block are rewritten: the kernel reads
    a few bytes around its input, which must therefore be pooled
    (`hip-winograd-guard-inputs`), and `hip-pool-allocs` only pools the
    entry block.

    A `hip.leaky_relu`, or a `hip.max` with a zero constant (ReLU), that is the
    only user of the conv result moves into the op as its `activation`.
    With `fuse-residual`, so does the chain
    `[act] -> [hip.mul by a splat constant] -> hip.add(r) -> [act]` when the
    conv has a bias and its shape is in the residual instances' class
    (`WinogradConvOp::isResidualClass`: even H and W, K a multiple of 8) and
    `r` has the result's type: `r` becomes
    the op's `residual`, the constant its `post_scale` and the last activation
    its `post_activation`. Every value in the chain must have one reader.
    A conv whose every reader is a `tensor.extract_slice` (a merged sibling
    group) stays on rocMLIR.

    The op leaves this pass without a configuration (`waves` 0): the
    compiler later picks the compiled instance by the shape rule
    (pickWinogradInstance). The pass runs first in the rocMLIR fusion passes
    when Winograd is on.
  }];
  let options = [
    Option<"fuseResidual", "fuse-residual", "bool", /*default=*/"true",
           "Take a residual add (with an optional scale before it and an "
           "activation after it) into the op">
  ];
  let dependentDialects = ["mlir::hip::HipDialect"];
}

def FoldBatchNormPass
    : Pass<"hip-fold-batchnorm", "mlir::func::FuncOp"> {
  let summary = "Fold constant-parameter hip.batch_norm into hip.conv weights";
  let description = [{
    Inference BatchNorm with constant parameters is the per-channel affine map
    `y = s * x + t`, `s = scale / sqrt(var + eps)`, `t = B - mean * s`. When
    its input is a `hip.conv`, or a `hip.add` of two `hip.conv`s, the scale is
    multiplied into each filter per output channel and the shift is added to
    one conv's bias (any existing biases are scaled by `s`). The batch norm
    disappears, so a following pointwise op fuses straight into the conv.

    Every intermediate result must have the batch norm as its only consumer,
    and the filters, biases, and batch-norm parameters must be readable at
    compile time. The rewritten filters are emitted as new inline
    `hip.constant`s; the originals are left for their other users, if any.
    Inline and file-backed carriers are read; memory-address carriers are
    not, so a batch norm over memory-backed weights is left in place.
  }];
}

def FoldSliceStackTransposePass
    : Pass<"hip-fold-slice-stack-transpose", "mlir::func::FuncOp"> {
  let summary = "Express a concat of slices of one tensor as a transpose of a view of that tensor";
  let description = [{
    A stack built by a `tensor.insert_slice` chain, where every piece is a
    unit-expanded chunk of one source tensor along one axis and the chunks tile
    that axis in order, is a view of the source with the axis split into
    `{count, chunk}`, permuted so the count sits at the stack dimension. The
    stack is replaced by `expand_shape` of the source followed by a
    `hip.transpose`. When the user is a `hip.transpose`, the transpose
    canonicalization composes the two; for other users the new transpose
    replaces the per-piece copies of the stack. The slices, expansions and
    inserts are removed when unused.

    The stack must have a single user, which must not be its destination
    (outs). Stacks from several sources, unequal chunks, non-unit strides, and
    dynamic shapes are left unchanged.
  }];
}

def FoldLayerNormPass
    : Pass<"hip-fold-layer-norm", "mlir::func::FuncOp"> {
  let summary = "Fold primitive single-axis LayerNorm chains and residual adds into one norm op";
  let description = [{
    A LayerNorm written as primitive HIP ops (ReduceMean, Sub, a square,
    ReduceMean, an epsilon Add, Sqrt or a reciprocal square root, and an
    optional per-channel Mul and Add) over the last axis is replaced by one
    hip.layer_norm with that epsilon, which accumulates in fp32. The square may
    be hip.mul(d, d) or hip.pow {2}; the normalization hip.div by hip.sqrt or
    hip.pow {0.5}, or hip.mul by hip.reciprocal(hip.sqrt), hip.div(1, sqrt) or
    hip.pow {-0.5}. Without a per-channel scale the norm gets a scale of ones.
    A same-shape hip.add that produces the norm input (a residual) folds with
    it into hip.skip_layer_norm, which also writes the sum for later users.

    A chain over one axis in front of the last one (LayerNorm2d over the
    channels of an NCHW tensor) is replaced by hip.transpose, hip.layer_norm
    over the last axis and the inverse hip.transpose; its scale and bias must
    hold their values on the normalized axis, such as [C, 1, 1], and are read
    as vectors through tensor.collapse_shape. This form is matched without
    the rank>4 packs. On the rocMLIR path a neighbouring anchor kernel takes
    the transpose as a view.

    Only f16 and f32 chains with a static normalized dimension and a scalar
    constant epsilon fold; an intermediate with other users stays for them. It runs
    in the shared ONNX->HIP head right after hip-fold-batchnorm, so any
    frontend that emits these HIP ops gets the fold, and on the rocMLIR path
    it runs before the fusion outlines the chain into elementwise kernels or
    the residual add into the producing GEMM.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect"
  ];
}
def ForwardConcatSlotsPass : Pass<"hip-forward-concat-slots", "mlir::func::FuncOp"> {
  let summary = "Write a packed concat slot in place and share it with its readers";
  let description = [{
    A bufferized concat is one `memref.copy` per input into a `memref.subview`
    of the concat buffer. When the slot is a packed row-major span (    batch-1
    channel concat, or any concat whose slice has no gaps) and the source is
    a private alloc that something writes, the pass builds an identity
    `hip.packed_view` of that span, retargets the writer and every other reader
    at it, and erases the copy and the private alloc. A skip connection then
    reads the concat buffer instead of keeping its own copy. A buffer copied
    into two concats is aliased into the first one; the second copy stays.

    A concat buffer whose only uses are those slot writes plus one copy of the
    whole buffer into a packed prefix of another buffer is replaced by that
    prefix, so a chain of concats does not copy the growing tensor.

    A concat buffer filled entirely by slot copies, whose inputs a later
    concat copies again at the same offsets (a dense block), becomes a
    `hip.packed_view` prefix of the later buffer and the repeated copies go
    away. Chained, a dense block shares one buffer and each input lands in it
    once.

    A strided slot (batch greater than 1 on a middle axis, or a concat of
    rows) is left on `memref.copy`: a dense store from the slot pointer would
    write the wrong addresses. So is a slot whose byte offset is not a
    multiple of 16: rocMLIR kernels declare their pointers 16-byte aligned.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::hip::HipDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def PromoteStridedHipOperandsPass
    : Pass<"hip-promote-strided-operands", "mlir::func::FuncOp"> {
  let summary = "Materialize identity-layout temporaries for DPS-input memrefs "
                "with non-identity layouts";
  let description = [{
    Walks every DestinationStyleOpInterface op. For each DPS-input memref with
    a non-identity layout (a non-zero offset or non-contiguous strides), inserts:

    ```mlir
    %tmp = memref.alloc() : memref<...identity-layout...>
    memref.copy %strided, %tmp : ..., ...
    // consumer is rewritten to read from %tmp instead of %strided
    memref.dealloc %tmp : memref<...identity-layout...>
    ```

    `hip.reverse` is skipped: its lowering reads the input through the memref
    descriptor, so promoting it would only add a copy.

    `hip.concat` reads each input from an offset-aware pointer, so contiguous
    views (identity strides with any offset) are not promoted. When promoting
    its strided inputs would launch at least one copy per input, the concat
    is instead rewritten to one `memref.copy` per input into a
    `memref.subview` of its output slot.

    DPS-init operands are intentionally left untouched because promoting a
    write target requires copy-back and must preserve read-before-write
    semantics. The production pipeline normally supplies identity-layout inits
    through fresh allocations, `hip.alloc_output`, or `IdentityLayoutMap` at
    function boundaries.

    The pass exists to bridge the contract gap between the IR (which can
    represent non-identity layouts faithfully) and runtime ABIs that receive a
    bare pointer with no offset or strides. Matching the DPS interface rather
    than a dialect or operation name covers plugin ops without dialect
    coupling. In the ONNX-to-HIP pipeline, this pass runs after linalg cleanup;
    the remaining DPS operations are HIP or plugin operations.

    Recommended pipeline position:
      hip-optimize-memrefs -> hip-promote-strided-operands -> hip-pool-allocs

    This placement ensures the new transient allocations are routed through
    the HIP memory pool instead of producing extra hipMalloc calls.
  }];
  let dependentDialects = [
    "mlir::memref::MemRefDialect"
  ];
}

def WinogradGuardInputsPass
    : Pass<"hip-winograd-guard-inputs", "mlir::func::FuncOp"> {
  let summary = "Copy hip.winograd_conv inputs that no memory pool backs into "
                "a pooled buffer";
  let description = [{
    The Winograd kernel reads up to `input_guard_bytes` before and after its
    input (its buffer descriptor is widened so the edge tiles' vector loads
    stay in range). The runtime allocates every memory pool with slack at
    both ends, so any pooled buffer can be read that far out; memory the
    compiler does not own (func arguments such as graph inputs and loop-body
    arguments, `hip.alloc_output` graph outputs, globals, host scratch) may
    not be.

    For each `hip.winograd_conv` with `input_guard_bytes > 0`, the pass
    follows the input through view-like ops to the buffer that owns it. If
    that is not a `memref.alloc` in the function's entry block (or a
    `hip.get_pool`), it inserts before the op:

    ```mlir
    %tmp = memref.alloc() : memref<...identity...>
    memref.copy %x, %tmp
    // hip.winograd_conv now reads %tmp
    memref.dealloc %tmp
    ```

    Convs that read the same input value share one copy (made before the
    first, freed after the last) unless an op between them may write that
    buffer, in which case the later conv gets its own copy.

    A guarded conv outside the entry block is an error (hip-pool-allocs only
    pools the entry block); the pass checks all convs before rewriting any.
    Ops with `input_guard_bytes = 0` are untouched.

    Pipeline position: after `hip-promote-strided-operands` and before the
    pool-allocs shape preconditions and `hip-pool-allocs`, so the copies are
    pooled. The HIP-to-LLVM lowering rejects a guarded input that is not a
    view of `hip.get_pool`.
  }];
  let dependentDialects = [
    "mlir::memref::MemRefDialect"
  ];
}

def PoolAllocsPass : Pass<"hip-pool-allocs", "mlir::func::FuncOp"> {
  let summary =
      "Pool memref.alloc ops into per-domain grow-on-demand i8 byte buffers";
  let description = [{
    Packs used memref.alloc ops in a single-block function into one byte pool
    per dominance domain. Each pool is obtained with hip.get_pool, and each
    original allocation is replaced with a memref.view at a computed byte
    offset.

    The pool size is computed as an SSA value and passed to hip.get_pool,
    which uses grow-on-demand semantics: the runtime grows the pool when the
    requested size exceeds current capacity.

    Static allocations use greedy best-fit offset assignment. By default, each
    dynamic allocation forms a separate lifetime group. Groups with pairwise
    disjoint member lifetimes may share a slab across different dynamic-size
    operands; the slab width is the runtime maximum of the group footprints.
    Grouped mode first best-fit-packs alignment-multiple allocations with
    SSA-identical ordered dynamic-size operands.

    Sub-buffer offsets are aligned to 256 bytes by default (configurable).

    Recommended pipeline position:
      hip-optimize-memrefs (optional) -> hip-pool-allocs -> hip-lower-allocs

    Dynamic size arithmetic and pool acquisition are emitted after their SSA
    dependencies and before every allocation in the corresponding domain.
  }];
  let options = [
    Option<"alignment", "alignment", "int64_t", /*default=*/"256",
           "Sub-buffer byte offset alignment (must be power of 2)">,
    Option<"emitFragmentationReport", "emit-fragmentation-report", "bool",
           /*default=*/"false",
           "Debug-only: emit per-domain packing remarks with lower-bound "
           "comparisons where representable. No effect on generated code.">,
    Option<"lifetimeOnly", "lifetime-only", "bool", /*default=*/"true",
           "Default: treat each dynamic alloc as a separate lifetime group. "
           "This permits slab reuse across different dynamic-size operands but "
           "does not pack gaps among allocs with identical operands. Set false "
           "to best-fit-pack alignment-multiple allocs with SSA-identical "
           "ordered dynamic-size operands before slab assignment; other allocs "
           "use per-size bins.">
  ];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def HoistAllocSizeArithPass
    : Pass<"hip-hoist-alloc-size-arith", "mlir::func::FuncOp"> {
  let summary = "Hoist pure allocation-size producers to dependency-safe "
                "allocation anchors";
  let description = [{
    Moves pure producers of used entry-block `memref.alloc` dynamic sizes
    before the earliest allocation allowed by their operands. A late read or
    non-speculatable operation stays in place, but its pure consumers can move
    before later allocations. This lets PoolAllocs reuse storage within a
    dominance domain even when not all sizes are available at function entry.

    The backward slice stops at allocations, region-bearing operations, and
    operations that are not `mlir::isPure`. Purity includes speculatability:
    division with an unknown divisor cannot move. Regions are excluded because
    they may capture values absent from the parent operation's operands.

    Producers are planned once in original block order, propagating the first
    permissible allocation anchor through their operands. Applying the plan
    afterward avoids repeated block-order recomputation. Moving only across an
    allocation preserves idempotence. Multi-block functions and nested
    allocations are skipped, matching the scope of PoolAllocs.

    Run after host-scalar materialization, dimension resolution, CSE, and
    canonicalization, and before `hip-pool-allocs`. This pass only moves existing
    operations; it does not fold shapes, duplicate computation, or move reads.
    PoolAllocs remains responsible for placing pool acquisitions and storage.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def MaterializeHostScalarsPass
    : Pass<"hip-materialize-host-scalars", "mlir::ModuleOp"> {
  let summary = "Redirect small host-accessed memref.alloc ops to a host-mapped "
                "scratch buffer";
  let description = [{
    Place small static buffers (up to 16 elements) in runtime-owned mapped
    scratch instead of the device pool. Follow aliases to find host loads
    and stores. Integer and index buffers qualify. Float buffers also need
    a HIP consumer. Reject unknown users.

    Tiny inline constant globals read by HIP ops get a scratch region too,
    filled by host stores of the initial value. Mutable globals and globals
    with `hip.external_data` are left alone.

    A small copy-filled integer shape buffer can also qualify when it has
    an explicit scalar readback. Require bounded contiguous aliases, scalar
    copies, and read-only consumers whose backend lowerings accept mapped
    inputs. Keep the copies and readback.
    Do not move general kernel destinations under this rule.

    Replace each allocation with a separate aligned `memref.view` of one
    `hip.get_host_scratch` buffer. Keep payload accesses in their original
    order. HIP-to-LLVM checks redundant readbacks separately. Every function
    shares that buffer, so slots are laid out across the module (disjoint per
    function) and every function requests the module total.

    Run after linalg-to-loops and before `hip-optimize-memrefs`. Buffer reuse
    can otherwise merge a host-written buffer into an allocation above the
    size limit. Pooling would then put its host store in device memory.
    See Pipelines.cpp and `test/lit/Pipeline/nonzero-host-shape-buffer.mlir`.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def LowerAllocsPass : Pass<"hip-lower-allocs", "mlir::func::FuncOp"> {
  let summary = "Lower memref.alloc to hip.alloc and insert hip.free";
  let description = [{
    Replaces memref.alloc operations with hip.alloc (device allocation via
    hipMalloc) and inserts hip.free for buffers that are not returned from
    the function.  Requires !hip.context as function argument 0.

    This pass bridges one-shot-bufferize output (generic memref allocations)
    to the HIP-specific lowering that produces hipMalloc/hipFree calls.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def RelaxMultiDynExpandShapePass
    : Pass<"hip-relax-multi-dyn-expand-shape", "mlir::func::FuncOp"> {
  let summary = "Rewrite memref.expand_shape ops with multiple dynamic output "
                "dims per reassociation group into memref.reinterpret_cast";
  let description = [{
    Workaround for upstream `expand-strided-metadata` (LLVM as of our
    prebuilt) asserting "There must be at most one dynamic size per group"
    when a `memref.expand_shape` carries a reassociation group containing
    more than one dynamic output dim — even though the op carries explicit
    `output_shape` operands that fully determine every dim's size.

    This pass matches exactly that case and rewrites the op into a
    `memref.reinterpret_cast` with explicit sizes/strides computed from the
    `output_shape` operands and the source's static layout.  The resulting
    `memref.reinterpret_cast` is already lowerable by the existing
    downstream LLVM-conversion patterns.

    Single-dyn-per-group `memref.expand_shape` and all `memref.collapse_shape`
    are left untouched — upstream handles those correctly.

    Canonical IR pattern that triggers a match (ONNX `Range -> Reshape`
    materialising 2-D position_ids):

        %expand = memref.expand_shape %src [[0, 1]]
                  output_shape [%bs, %ss]
                  : memref<?xi64> into memref<?x?xi64>

    After this pass:

        %cast = memref.reinterpret_cast %src to
                  offset: [0], sizes: [%bs, %ss], strides: [%ss, 1]
                  : memref<?xi64> to memref<?x?xi64>

    Pipeline placement: very first sub-pass of `buildHipToLLVMPipeline`,
    immediately before `memref::createExpandStridedMetadataPass()`.

    Retirement: when upstream `expand-strided-metadata` is upgraded to
    consult `output_shape`, this pass becomes a no-op and can be deleted.
  }];
  let dependentDialects = [
    "mlir::affine::AffineDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def ResolveTensorDimsPass
    : Pass<"hip-resolve-tensor-dims", "mlir::func::FuncOp"> {
  let summary = "Fold `tensor.dim` queries via upstream reify patterns "
                "(pre-bufferize)";
  let description = [{
    Per-`func.func` greedy rewrite that wraps upstream MLIR's
    `populateResolveRankedShapedTypeResultDimsPatterns` (plus the
    `InferShapedTypeOpInterface` companion populator and the tensor-
    dialect canonicalisers) in a single fixed point. Folds `tensor.dim`
    of any op carrying `ReifyRankedShapedTypeOpInterface` --
    `tensor.expand_shape`, `tensor.collapse_shape`, `tensor.pad`, and
    every HIP DPS op (which carries the interface via the dialect's
    own external models registered in `InitAllPasses.h`).

    Coverage assumes
    `mlir::tensor::registerInferTypeOpInterfaceExternalModels` has
    been wired into the dialect registry; without that registration
    the upstream patterns are inert and reshape-dim queries silently
    fall through to bufferize, where they get materialised as
    `memref.dim` of a reshape op and explode the dominance domain
    count of `--hip-pool-allocs`.

    Pipeline placement: between `--hip-infer-shapes` and
    `--one-shot-bufferize`, so refined dim values propagate into
    bufferize's allocation sizing. Idempotent.
  }];
  // affine + arith are materialised by the upstream reify folds
  // (`affine.apply` for collapse products, `arith.constant` for static
  // slots); tensor is already loaded as the input dialect, so it is not
  // listed here.
  let dependentDialects = [
    "mlir::affine::AffineDialect",
    "mlir::arith::ArithDialect"
  ];
}

def ResolveMemRefDimsPass
    : Pass<"hip-resolve-memref-dims", "mlir::func::FuncOp"> {
  let summary = "Fold `memref.dim` of view ops to root-buffer dims "
                "(post-bufferize, before pooling)";
  let description = [{
    Post-bufferize twin of `--hip-resolve-tensor-dims`: re-applies the
    reify-based `memref` dim folds plus the `memref.dim` canonicalisers so
    `memref.dim` of a `memref.subview` / `expand_shape` / `collapse_shape` /
    `view` folds to a dim of the root buffer (ultimately `memref.dim` of a
    function argument).

    The strided views that pin these queries are created during bufferization
    and by `--hip-promote-strided-operands`, i.e. after resolve-tensor-dims
    ran, so the patterns had nothing to fold then. Re-rooting the size to a
    block-top arg dim lets `--hip-hoist-alloc-size-arith` lift it, so
    `--hip-pool-allocs` shares one pool across many allocs instead of splitting
    a dominance domain per alloc. Placement: after promote-strided-operands /
    materialize-host-scalars, before the final CSE / hoist-alloc-size-arith /
    pool-allocs sequence. Idempotent. See ResolveMemRefDims.cpp for the
    before/after IR.
  }];
  let dependentDialects = [
    "mlir::affine::AffineDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def LoopBodyToOutParamsPass
    : Pass<"hip-loop-body-to-out-params", "mlir::ModuleOp"> {
  let summary = "Promote outlined hip.loop body returns to out-param ABI";
  let description = [{
    Runs AFTER `one-shot-bufferize` and BEFORE the pool/lowering passes that
    consume the out-param ABI.

    `onnx-loop-outline` emits each `hip.loop` body as a private
    `func.func` named `*_loop_body_*`. After bufferization those helpers
    still return loop-carried memrefs, while `convert-hip-to-llvm`
    LoopLowering expects the out-param ABI (`v_in` + `v_out` per
    loop-carried value, with `{bufferize.result}` on each out-param).

    This is the loop-body out-param ABI, which is INTERNAL to the DLL and
    unrelated to the graph-entry output allocator ABI. `@main_graph`
    outputs are handled by `hip-use-output-allocator` (`hip.alloc_output`
    + EP callback); this pass only promotes the private `*_loop_body_*`
    helpers by calling MLIR's `promoteBufferResultsToOutParams` with
    `modifyPublicFunctions = false` and a filter on `*_loop_body_*` only.

    Example (one loop-carried memref):
      Before:  private @body(..., %v_in) -> memref<16xf32> { return %out }
      After:   private @body(..., %v_in, %v_out {bufferize.result}) { return }
  }];
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def UseOutputAllocatorPass
    : Pass<"hip-use-output-allocator", "mlir::func::FuncOp"> {
  let summary = "Rewrite returned memref.alloc outputs to hip.alloc_output";
  let description = [{
    Replaces each graph-output memref.alloc with hip.alloc_output, reusing the
    alloc's dynamic-size operands and setting out_idx to its position in
    func.return.  Output buffers then come from the EP output allocator (the EP
    owns and frees them) instead of being deallocated or pooled.

    An alloc counts as a graph output when func.return hands it back -- either
    directly, or after it passes through view ops (memref.cast,
    memref.collapse_shape, memref.expand_shape, memref.subview, any number of
    them).  The pass uses BufferViewFlowAnalysis to check this: an alloc is an
    output if any value made from it via those view ops is returned.  This
    handles reshaped / cast / subview'd outputs without special-casing each op.
    The view ops between the alloc and the return are left in place.

    Only public (graph-entry) functions are rewritten.  Private helpers (e.g.
    outlined onnx.Loop bodies) also take a !hip.context arg and return allocs,
    but those buffers stay inside the DLL and are not EP outputs, so they are
    left unchanged.  Functions whose arg 0 is not !hip.context are skipped too.

    Leaves the function signature and func.return untouched.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def FoldConstantExtractsPass
    : Pass<"hip-fold-constant-extracts", "mlir::func::FuncOp"> {
  let summary = "Resolve constant-index `tensor.extract` of assembled "
                "constant vectors to the scalar they read";
  let description = [{
    Resolves a `tensor.extract` whose indices are constants through a chain
    of static-offset, unit-stride `tensor.insert_slice` ops to the element
    it reads: an operand of a `tensor.from_elements`, an element of an
    inline integer `hip.constant`, or an element of any other integer
    constant. Other producers, non-constant indices, and dynamic or strided
    slices keep the extract.

    The canonical case is an ONNX shape vector such as
    `ConstantOfShape(Concat(Shape(q)[0:1], [0, 512]))`: upstream folds stop
    at the `insert_slice` and `hip.constant` has no folder, so without this
    pass each element reaches runtime as a device-to-host copy plus a
    stream sync.

    Only the resolved extracts are rewritten, and only the producers they
    leave without uses are erased. Everything else, including code that was
    already dead, is left as is, so functions without a resolvable extract
    are unchanged.

    Pipeline placement: immediately before `--hip-infer-shapes`, whose
    reify walk then sees these scalars as constants, and before
    `--hip-externalize-constants`, which may replace the inline
    `hip.constant` payloads read here. Idempotent.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect"
  ];
}

def FoldExtractSlicesPass
    : Pass<"hip-fold-extract-slices", "mlir::func::FuncOp"> {
  let summary = "Resolve `tensor.extract_slice` through the "
                "`tensor.insert_slice` chain it reads";
  let description = [{
    Resolves a `tensor.extract_slice` through a chain of `tensor.insert_slice`
    ops to the value it reads. A slice that lies inside what one
    `insert_slice` wrote is read from the inserted value; a slice that
    `insert_slice` did not touch is read from the tensor it wrote into. The
    slice is replaced by the value the walk ends in when it reads all of it,
    and by a slice of that value otherwise. The producers this leaves without
    a reader are erased.

    The canonical case is an ONNX `Slice` or `Split` that reads back an
    operand of a `Concat`: the upstream folder resolves a slice only against
    the `insert_slice` that produced its source, the last operand, so a read
    of any other operand copies every operand into the concatenation first.

    Only static, unit-stride, rank-preserving slices are resolved. A slice
    that reads from more than one inserted value, an empty slice, and a
    function without a resolvable slice are left unchanged.

    Pipeline placement: in the shared ONNX-to-HIP head, after
    `--convert-onnx-to-hip`, so that the fusion passes of both flows see the
    reader next to the value it reads. Idempotent.
  }];
  let dependentDialects = [
    "mlir::tensor::TensorDialect"
  ];
}

def InferShapesPass : Pass<"hip-infer-shapes", "mlir::ModuleOp"> {
  let summary = "Refine dynamic dims in HIP DPS op result types via "
                "`ReifyRankedShapedTypeOpInterface`";
  let description = [{
    Walks every op that implements `ReifyRankedShapedTypeOpInterface` and
    has at least one `RankedTensorType` result (memref-mode DPS ops are
    skipped). For each such op, calls `reifyResultShapes` to discover
    static dim values that the op contract knows but the IR types still
    spell as `?`, and refines:

      1. The DPS `outs` operand's producer result type, when the producer
         is a `tensor.empty` -- the only zero-cost refinement we can do
         today. The tensor.empty is rebuilt with the refined shape; any
         dynamic dim operands that became static are dropped.
      2. The op's own result type, in place.
      3. Each consumer whose operand type no longer matches: a
         `tensor.cast` is inserted on the use-edge to bridge the new
         (more-static) type back to the original type. DPS consumers
         that take the refined value as their `outs` operand are
         deliberately NOT cast back -- they will be refined in turn on
         the same module walk (topo-ordered by IR position).

    Why DPS-aware
    -------------
    HIP DPS ops require `result_type == outs_operand_type`, so refining
    the op's result without matching the outs operand's producer would
    produce a verifier error. This pass handles the DPS contract by
    rewriting the producer at the same time as the result type. See
    [docs/design/hip-shape-inference.md](docs/design/hip-shape-inference.md)
    for the full design discussion.

    Pipeline placement
    ------------------
    Wired into `buildOnnxToHipPipelineTail` (the shared post-conversion
    segment of `buildOnnxToHipPipeline`) immediately after
    `convert-onnx-to-hip` and before `one-shot-bufferize`. Refining
    tensor result types BEFORE bufferize propagates static dims through
    the alloc / pool sizing computations and removes spurious
    `memref.dim` ops that the legalisation chain would otherwise leave
    at the top of the function. The pass is also a no-op when no op in
    the function carries the interface (or when no further refinement
    is possible), so it is safe to run unconditionally on every model.

    Idempotent: a second invocation that finds no further refinements is
    a no-op.

    Example:
    ```mlir
    // before
    %empty = tensor.empty(%dynM, %dynN) : tensor<?x?xf16>
    %y = hip.matmul(%ctx) ins(%a, %b : tensor<2x4xf16>, tensor<4x8xf16>)
                          outs(%empty : tensor<?x?xf16>) -> tensor<?x?xf16>

    // after
    %empty = tensor.empty() : tensor<2x8xf16>
    %y = hip.matmul(%ctx) ins(%a, %b : tensor<2x4xf16>, tensor<4x8xf16>)
                          outs(%empty : tensor<2x8xf16>) -> tensor<2x8xf16>
    ```
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def InferLoopBodyShapesPass
    : Pass<"hip-infer-loop-body-shapes", "mlir::ModuleOp"> {
  let summary = "Rank-establish unranked tensors inside outlined hip.loop "
                "body functions before `convert-onnx-to-hip`";
  let description = [{
    Runs AFTER `onnx-loop-outline` and BEFORE `convert-onnx-to-hip`. The
    importer (MorphiZen) emits `tensor<*xT>` (unranked) for values whose
    shape it cannot infer -- most commonly an outlined `hip.loop` body's
    loop-carried output (e.g. an `onnx.Concat` that accumulates along the
    sequence axis). `convert-onnx-to-hip`'s op converters require ranked
    result types (`ConcatConversion` bails on unranked), so an unranked
    body output blocks conversion AND leaves the body `func.return`
    operand type-incompatible with the func signature.

    This pass closes that gap by, for every `hip.loop` body func:
      1. Seeding the body's loop-carried block args from the loop op's
         `$v_init` operand types (already ranked post-outline; done for
         robustness / parity with onnx-mlir `ONNXLoopOp::inferShapes`).
      2. Forward-inferring unranked `onnx.*` result types from operand
         types (currently: `onnx.Concat`), iterated to a fixed point.
      3. Loop-contract backstop: any loop-carried body output still
         unranked is set to the matching `$v_init` type -- the ONNX Loop
         spec guarantees body-output type == loop-carried-input type.
      4. Reconciling the body func's declared result types from the (now
         ranked) terminator operand types.

    Post-conversion `--hip-infer-shapes` still handles all `?`-dim
    narrowing on HIP-dialect ops; this pass only establishes rank so
    conversion can proceed.

    Example (one body func):
    ```mlir
    // before
    func.func private @loop_body(%ctx, %i, %c, %acc: tensor<1x?x1152xf16>, ...)
        -> tensor<*xf16> {
      %a = hip.multi_head_attention ... : tensor<?x?x?xf16>
      %r = "onnx.Concat"(%acc, %a) {axis = 1} :
             (tensor<1x?x1152xf16>, tensor<?x?x?xf16>) -> tensor<*xf16>
      return %r : tensor<*xf16>
    }

    // after
    func.func private @loop_body(%ctx, %i, %c, %acc: tensor<1x?x1152xf16>, ...)
        -> tensor<1x?x1152xf16> {
      %a = hip.multi_head_attention ... : tensor<?x?x?xf16>
      %r = "onnx.Concat"(%acc, %a) {axis = 1} :
             (tensor<1x?x1152xf16>, tensor<?x?x?xf16>) -> tensor<1x?x1152xf16>
      return %r : tensor<1x?x1152xf16>
    }
    ```
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::func::FuncDialect"
  ];
}

def FixLoopAccumulatorOffsetPass
    : Pass<"hip-fix-loop-accumulator-offset", "mlir::func::FuncOp"> {
  let summary = "Rewrite frozen Concat-accumulator offsets in outlined "
                "hip.loop body functions to iter-driven offsets";
  let description = [{
    Out-param promotion + the LoopLowering trampoline alias each loop-carried
    `v_in` arg and its `{bufferize.result}` `v_out` out-param onto one
    immutable memref descriptor, so `memref.dim %v_in, %cN` is frozen at the
    v_init dim every iteration. A growing-Concat accumulator then appends each
    chunk at that frozen offset and only the last chunk survives.

    This pass rewrites each chunk-append `memref.subview` OFFSET from the frozen
    `memref.dim` to the real per-iter chunk start: `seqlens_k[iter]` (read via a
    synchronized `hip.readback_scalar` of the body's first
    `hip.gather -> memref<1xi32>`), or `iter * chunk_size` when there is no
    seqlens gather. Only OFFSETs are touched. Runs after out-param promotion
    and before the pool/hoist passes. See FixLoopAccumulatorOffset.cpp for the
    matcher and a Before/After snippet.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def ResolveExternConstantsPass
    : Pass<"hip-resolve-extern-constants", "mlir::ModuleOp"> {
  let summary = "Replace extern memref.global constants with "
                "hip.get_constant ops";
  let description = [{
    Resolves externalized constants (memref.global ops with hip.external_data
    attributes produced by --convert-onnx-to-hip) by replacing each
    memref.get_global with a hip.get_constant(%ctx, %index) operation.

    The index is read from the hip.external_data attribute on each extern
    memref.global. The !hip.context is taken from function argument 0
    (inserted by --hip-add-context-arg).

    The runtime is responsible for loading the constants.bin file
    via morphizen::FileSystem, uploading constants to GPU memory, and
    returning GPU pointers via hipdnn_ep_constant_get(state, index).

    This pass should run after all buffer optimizations (hip-pool-allocs,
    hip-lower-allocs) and before --convert-hip-to-llvm.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def ExternalizeConstantsPass
    : Pass<"hip-externalize-constants", "mlir::ModuleOp"> {
  let summary = "Apply storage policy to hip.constant carriers";
  let description = [{
    Validates every `hip.constant` and the unique compiler-owned absolute order,
    appends unmarked plugin carriers in stable module walk order, plans one
    64-byte-aligned layout, serializes the current constants.bin/json artifacts,
    and only then commits IR rewrites and the existing parallel module metadata
    arrays.

    Inline carriers below the threshold become `arith.constant`. Carriers at or
    above it, plus every file-backed or memory-backed carrier when
    externalization is enabled, become the existing private extern
    `memref.global` +
    `bufferization.to_tensor` bridge consumed by
    `hip-resolve-extern-constants`.

    With `skip-constant-data`, a file-backed carrier of at least 1.6e9
    logical elements (4-bit `hip.gather_block_quantized` data counts two per
    byte) whose every use is the `data` operand of an axis-0 `hip.gather` or
    `hip.gather_block_quantized` gets a `disk_resident` unit entry in its
    `hip.external_data`, takes no range in the GPU constants layout, and is
    recorded with source kind `DiskFile`.

    This pass preserves full-sidecar, streaming, and hybrid skip-data behavior.
    It must run after all constant producers and shape inference, and before
    canonicalization and bufferization.
  }];
  let options = [
    Option<"externalizeMinNumElements", "externalize-min-num-elements",
           "int64_t", /*default=*/"0",
           "Minimum number of tensor elements to externalize (0 = disabled)">,
    Option<"externalizeOutputDir", "externalize-output-dir", "std::string",
           /*default=*/"\"\"",
           "Directory for constants-file .constants.bin/.json files (empty = cwd)">,
    Option<"skipConstantData", "skip-constant-data", "bool",
           /*default=*/"false",
           "Use existing streaming/hybrid source metadata instead of writing "
           "all constant bytes to constants.bin">
  ];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::memref::MemRefDialect",
    "mlir::bufferization::BufferizationDialect"
  ];
}

def SplitDuplicateDpsInitsPass
    : Pass<"hip-split-duplicate-dps-inits", "mlir::func::FuncOp"> {
  let summary = "Give repeated tensor.empty DPS init uses distinct allocations";
  let description = [{
    CSE may merge pure, same-typed `tensor.empty` operations that seed unrelated
    destination-style operations. The sharing carries no tensor-level data
    dependence, but preserving it through bufferization can alias outputs that
    must be distinct and can form large One-Shot Bufferize alias classes.

    The pass preserves the first DPS init use of each `tensor.empty` and
    replaces later init uses with fresh `bufferization.alloc_tensor` operations.
    This is value-preserving because both operations produce undefined tensor
    contents. Non-empty init values remain unchanged. Downstream lifetime
    analysis may still reuse the resulting buffers.

    Run this pass after CSE and before One-Shot Bufferize.

    Before (post-CSE; one %e feeds two DPS ops):

        %e = tensor.empty() : tensor<AxBxf16>
        %a = hip.sigmoid ... outs(%e)
        %b = hip.tanh    ... outs(%e)

    After:

        %e  = tensor.empty()               : tensor<AxBxf16>
        %e2 = bufferization.alloc_tensor() : tensor<AxBxf16>
        %a = hip.sigmoid ... outs(%e)
        %b = hip.tanh    ... outs(%e2)
  }];
  let dependentDialects = [
    "mlir::bufferization::BufferizationDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def MergeSiblingMatmulsPass
    : Pass<"hip-merge-sibling-matmuls", "mlir::func::FuncOp"> {
  let summary = "Merge hip.matmul/hip.gemm/hip.matmul_nbits/hip.conv ops that apply constant weights to one activation";
  let description = [{
    Matmuls (or gemms) in one block that read the same context and activation
    and have rank-2 constant weights with the same K, element type and transB
    are replaced by one op over the weights concatenated along N (the rows of
    a transposed weight are appended). A gemm needs alpha = beta = 1 and a
    constant bias of shape [N], which is concatenated the same way. A
    matmul_nbits needs constant packed weights and scales, no zero points,
    g_idx or bias, and equal attributes other than N; its packed bytes and
    scales are appended and N becomes the sum. An ungrouped conv with a
    constant filter [N, C, ...], equal kernel shape, strides, pads and
    dilations, and a constant bias [N] on every member or none, merges along
    its output channels. Each original result becomes a `tensor.extract_slice`
    of the merged result (a channel slice for a conv). The merged
    constants are new inline `hip.constant`s built at compile time, so every
    weight and bias must be readable (inline or file-backed carriers;
    memory-address carriers are not read). The original constants are left
    for their other users.

    The pointwise ops that follow every member of a group in the same way (a
    Relu after each conv, for example) are applied once to the merged result
    before the slices, where the kernel of the wide op takes them as its
    epilogue. Only the leading ops that all members share move, and each must
    map one tensor operand element by element, take only inline scalar
    constants besides it, keep the type, lower inside a kernel (a
    floating-point mod does not), and be the only reader of the op before it.
    An op is also cloned before the first member, so any other operand it
    keeps (a context, say) must be defined before that member; otherwise the
    op and those after it stay. A float matmul or gemm whose merged N is at
    most 64 with a reduction at least 16 times as deep relies on split-K, which
    keeps only linear epilogue ops and f32 or f16 results, so only the leading
    ops of that kind move. Any other op stays on its member's slice.

    The slices are strided views, so by default (require-kernel-readers) a
    sibling joins only in the entry block of `main_graph`, and only when its
    one reader path reaches an anchor (conv, matmul, gemm) through fusable
    views and pointwise ops. Each pointwise op lowers inside a kernel, takes the
    slice as an input and may take other static tensors (a bias, say) that
    become prologue inputs, as long as the prologue's full-size loads, repeated
    on each reload of the anchor operand, fit the anchor fusion's budget. The
    budget is applied per prologue module: a broadcast or a slice on the path
    ends one module and starts the next, and an expand to a run-time shape is
    not absorbed. A pointwise op with a second tensor input must start from a
    tensor.empty, and every tensor on the path must be one a kernel can carry
    (integers up to 32 bits, f16, bf16 and f32).
    The anchor must read the slice as data (a filter, bias or gemm C does not
    count) and have only static operands. The rocMLIR anchor
    fusion then reads the slice in place. Any other reader, a graph output
    included, would copy it.

    Ops with a transposed A, dynamic K or N, non-constant weights, or siblings
    in another block are left unchanged.
  }];
  let options = [
    Option<"minSiblings", "min-siblings", "int64_t", "2",
           "Smallest number of sibling matmuls to merge">,
    Option<"requireKernelReaders", "require-kernel-readers", "bool", "true",
           "Merge only siblings whose one reader is an anchor, through "
           "fusable views and pointwise ops">
  ];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def FoldSpaceToDepthIntoConvPass
    : Pass<"hip-fold-space-to-depth-into-conv", "mlir::func::FuncOp"> {
  let summary = "Fold a space-to-depth in front of a hip.conv into its filter";
  let description = [{
    A space-to-depth of block r in front of a convolution, written as strided
    slices and a concatenation (a YOLOv5 Focus layer) or as reshape /
    transpose / reshape (an ONNX SpaceToDepth), becomes a convolution of the
    original tensor with kernel r*k, stride r*s and pads r*p. Channel c' of
    the convolution input must be x[:, c, r*u + dy, r*v + dx] for one channel
    c of x and an offset (dy, dx) < r, with x's spatial extents exactly r
    times the input's; the filter weight w[o, c', i, j] moves to
    [o, c, r*i + dy, r*j + dx] (weights of two input channels that read the
    same phase add up). Every phase of every channel of x must be read, so
    that the multiply-adds stay the same (a missing phase would be a block of
    zero taps), and the moves in between must have no other reader, so that
    the copy that rearranges x goes away.

    Which element of x each input element is follows from applying the
    static slices, insert_slices, reshapes, transposes and concatenations in
    between to a tensor of element numbers at compile time; x has at most
    2^24 elements. Ungrouped, undilated 2-D convolutions with a readable
    constant filter (inline or file-backed carriers) only.
  }];
  let dependentDialects = [
    "mlir::hip::HipDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def FoldPointwiseConvPairPass
    : Pass<"hip-fold-pointwise-conv-pair", "mlir::func::FuncOp"> {
  let summary = "Merge a 1x1 hip.conv into the hip.conv it reads or feeds";
  let description = [{
    Two convolutions with nothing between them, one of them 1x1 with stride
    1 and no padding, become one convolution with the geometry of the other:
    the 1x1 filter is a matrix over the channels and is multiplied into the
    other filter at compile time, and its bias is carried through. After a
    1x1 convolution with a nonzero bias, the KxK convolution must not pad
    (its padding would see zeros where the merged one sees the bias).

    The first convolution's result must have no other reader, both must be
    ungrouped, undilated 2-D convolutions with readable constant filters and
    biases, and the merged convolution must do no more multiply-adds than
    the two (a 1x1 that narrows the channels after a KxK convolution merges,
    one that widens them does not).
  }];
  let dependentDialects = ["mlir::hip::HipDialect"];
}

def ConvToGemmPass : Pass<"hip-conv-to-gemm", "mlir::func::FuncOp"> {
  let summary = "Rewrite float hip.conv ops that are GEMMs into hip.gemm";
  let description = [{
    Runs in the rocMLIR flow before kernels are outlined, where the default
    flow's hip-fusion-transform runs too late: by then rocMLIR has already
    taken the conv as a convolution kernel. A conv that reads a
    hip.dequantize_linear or feeds a hip.quantize_linear is left to the
    integer anchors.

    Rewrites: PatchEmbedConvToGemm (stride equal to kernel, no padding or
    dilation, more than one element per patch unless the input is a single
    patch), and PointwiseConvToGemm (a batch-1 1x1 f32 conv with a constant filter whose
    activations are at most 4 times its size: a GEMM against the filter stored
    once as [C, M], with a stride becoming a strided slice of the input).
  }];
  let dependentDialects = ["mlir::hip::HipDialect",
                           "mlir::tensor::TensorDialect"];
}

def FoldSliceIntoConvPass
    : Pass<"hip-fold-slice-into-conv", "mlir::func::FuncOp"> {
  let summary = "Compute only the sliced outputs of a hip.conv";
  let description = [{
    A static tensor.extract_slice that is the only reader of a 2-D hip.conv
    becomes a convolution of just the sliced outputs: an output-channel slice
    slices the filter rows and bias entries at compile time, a batch slice
    slices the input's batch, and a spatial crop convolves the matching crop
    of the input with the slice's step folded into the stride and the pads
    recomputed for the crop. A crop of the input is a copy, so a spatial
    crop is taken only when it keeps at most half of the output positions.
    Ungrouped, undilated convolutions; a channel slice needs a readable
    constant filter and bias.

    With `fold-steps=false`, a slice that steps over spatial positions is
    left as it is: the step would raise the convolution's stride, which pays
    off only where a strided convolution runs in proportion to its outputs.
  }];
  let options = [
    Option<"foldSteps", "fold-steps", "bool", /*default=*/"true",
           "Fold a spatial step of the slice into the convolution's stride">
  ];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def RecognizePermutationPass
    : Pass<"hip-recognize-permutation", "mlir::func::FuncOp"> {
  let summary = "Replace data movement that only permutes one tensor by one "
                "transpose";
  let description = [{
    Takes each group of static tensor.extract_slice, tensor.insert_slice,
    tensor.expand_shape, tensor.collapse_shape, hip.transpose and hip.concat
    ops that end in one op and read one tensor, each op read only by ops of
    the group (an insert_slice may also write into a tensor.empty). It follows
    at compile time which element of that tensor each result element is.
    When the result is the tensor reshaped and its axes permuted, the group
    is replaced by reshapes around at most one hip.transpose: a split into
    equal pieces that are stacked on a new axis and transposed, as exporters
    write a layout change, becomes one transpose.

    The group is replaced when it copies at least twice, or copies once and
    the result is a plain reshape. Tensors are limited to 2^24 elements and a
    group to 256 ops, since the group is followed element by element.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def SpecializeMainGraphInputsPass
    : Pass<"hip-specialize-main-graph-inputs", "mlir::ModuleOp"> {
  let summary = "Compile @main_graph for given static input shapes";
  let description = [{
    Each `input-shapes` entry `<name>:<d0>x<d1>x...` names a `@main_graph`
    argument by its `onnx.name` and gives every dimension a size. The
    argument takes that static type and a `tensor.cast` back to the old type
    feeds its readers, so the ONNX ops keep their types and the conversion
    and canonicalization that follow propagate the static sizes. A model with
    a dynamic batch then compiles as a static one for that batch, which the
    rocMLIR fusion needs: it takes only static operands.

    The rank must match and every static dimension must equal the given
    size; otherwise the pass fails and leaves the IR unchanged. An empty list
    does nothing.

    The module is named `model_<shape>_...` (one `<shape>` per entry, in the
    order given) so that the constant files of compiles for different shapes
    into one file system do not overwrite each other.

    ```mlir
    // input-shapes=x:4x8
    func.func @main_graph(%arg0: tensor<?x8xf32> {onnx.name = "x"}) ... {
      %0 = "onnx.Relu"(%arg0) : (tensor<?x8xf32>) -> tensor<?x8xf32>
    // ->
    func.func @main_graph(%arg0: tensor<4x8xf32> {onnx.name = "x"}) ... {
      %cast = tensor.cast %arg0 : tensor<4x8xf32> to tensor<?x8xf32>
      %0 = "onnx.Relu"(%cast) : (tensor<?x8xf32>) -> tensor<?x8xf32>
    ```
  }];
  let options = [
    ListOption<"inputShapes", "input-shapes", "std::string",
               "Static input shapes, each `<name>:<d0>x<d1>x...`">
  ];
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def RefineStaticReshapesPass
    : Pass<"hip-refine-static-reshapes", "mlir::func::FuncOp"> {
  let summary = "Give a tensor.reshape with a constant shape a static result";
  let description = [{
    A `tensor.reshape` whose shape operand is a constant (an
    `arith.constant` or a `tensor.from_elements` of constants) with no
    negative entry has a static result even when its result type says `?`,
    as ONNX Reshape conversions leave it once the input shapes are fixed. The
    result takes the static type and a `tensor.cast` back to the old type
    feeds its readers, so a following canonicalization carries the sizes on.
    A reshape whose source is static and has a different element count is
    left alone.
  }];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def ReportResidualDynamicPass
    : Pass<"hip-report-residual-dynamic", "mlir::ModuleOp"> {
  let summary = "Count convolutions and matrix products left with dynamic "
                "shapes";
  let description = [{
    After `hip-specialize-main-graph-inputs` every convolution and matrix
    product should have static operands; one that does not keeps the
    rocMLIR fusion away from it. This pass counts the hip conv, gemm, matmul
    and quantized conv / matmul ops in `@main_graph` with an operand or
    result that is not statically shaped, records the count as the module
    attribute `hip.residual_dynamic`, and prints it with the locations of
    the first three to stderr.
  }];
}

def CheckBatchIndependencePass
    : Pass<"hip-check-batch-independence", "mlir::ModuleOp"> {
  let summary = "Check that no op of @main_graph mixes the samples of a "
                "batch";
  let description = [{
    Sets the module attribute `hip.batch_independent` to whether a batch can
    be padded with filler rows up to a larger compiled batch and the first
    rows of the result kept. Runs on the ONNX IR (`isBatchIndependent`):
    starting from dim 0 of every `@main_graph` argument whose dim 0 is
    dynamic, it follows the batch axis through an allow-list of ONNX ops that
    keep it apart (element-wise ops, Q/DQ, convolutions and pools on axis 0,
    reductions, softmax and concatenations on other axes, transposes,
    reshapes that keep the rows, matrix products that do not contract it).
    Any other op that reads a batched value, a value computed from the batch
    size, or a graph output without the batch at dim 0 makes it false, and a
    remark names the op.
  }];
}

#endif // HIP_PASSES
