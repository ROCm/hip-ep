/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===-- Passes.td - passes of the rocMLIR flow -------------*- tablegen -*-===//
//
//===----------------------------------------------------------------------===//

#ifndef HIP_ROCMLIR_PASSES
#define HIP_ROCMLIR_PASSES

include "mlir/Pass/PassBase.td"

def RocMlirMergeSiblingAnchorsPass
    : Pass<"hip-rocmlir-merge-sibling-anchors", "mlir::func::FuncOp"> {
  let summary = "Merge hip.matmul/hip.gemm/hip.matmul_nbits/hip.conv ops that apply constant weights to one activation";
  let description = [{
    The sibling merge of the rocMLIR flow. `hip-merge-sibling-matmuls` is the
    generic pass it was copied from; each flow has its own rules on which ops
    join.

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

    With `shared-readers` a conv also joins when the value its slice
    replaces is read only by anchors, each directly and as data (the anchor
    fusion reads the slice in place in every one of them), and by channel
    concats (`tensor.insert_slice` of the whole tensor as a channel block, or
    `hip.concat` on axis 1) of a batch of 1, which copy the slice: one
    contiguous span. The pointwise ops between such a conv and those readers
    must all move onto the merged result; otherwise the conv stays out, and
    so does a conv with any other kind of reader. Nothing is priced. The
    merged result and filter stay below 2^31 bytes.

    A conv with the derived mark (`hip.fusion_derived`) of the conv rewrites
    around a concat and an add is no sibling. With `mark-derived` a merged
    conv gets the mark, so that `hip-split-conv-over-concat`, which runs
    after this pass and removes the marks, does not split it.

    Ops with a transposed A, dynamic K or N, non-constant weights, or siblings
    in another block are left unchanged.
  }];
  let options = [
    Option<"minSiblings", "min-siblings", "int64_t", "2",
           "Smallest number of siblings to merge">,
    Option<"requireKernelReaders", "require-kernel-readers", "bool", "true",
           "Merge only siblings whose one reader is an anchor, through "
           "fusable views and pointwise ops">,
    Option<"markDerived", "mark-derived", "bool", /*default=*/"false",
           "Put the derived mark on a merged conv">,
    Option<"sharedReaders", "shared-readers", "bool", /*default=*/"false",
           "With require-kernel-readers, a conv also joins that several "
           "anchors read or that a channel concat copies">,
    Option<"verbose", "verbose", "bool", /*default=*/"false",
           "Print each merged conv group that has such a member">
  ];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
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
    single-use result of an anchor (isAnchorOp), the op is rebuilt on
    the anchor's result and the chain is replayed after it. The anchor fusion
    then takes the op into the kernel's epilogue instead of running it as a
    kernel of its own behind a view it cannot absorb, such as the crop after
    a decomposed ConvTranspose. The op then also computes the elements that
    the chain drops, so the anchor's result may have at most 50% more
    elements than the op's input.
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

def FuseRocMlirAttentionPass
    : Pass<"hip-fuse-rocmlir-attention", "mlir::func::FuncOp"> {
  let summary = "Choose the attention anchors of the rocMLIR fusion: wrap "
                "an attention held as separate ops in one "
                "hip.rocmlir_attention and mark each "
                "hip.multi_head_attention a kernel takes";
  let description = [{
    The pass chooses the attention anchors once, before any other pass of the
    rocMLIR fusion, and states the choice in the IR. Every later pass reads it
    there (isAttentionAnchor), so the passes that prepare the graph and the
    anchor fusion agree on which attention is an anchor.

    From each hip.miopen.softmax of main_graph, the pass collects the ops
    that can form one attention with it: up through the ops on the scores
    to a hip.matmul (with a scalar scale on its operands), and down through
    reshapes and a cast to the hip.matmul that reads the probabilities. Each
    collected value has one reader. The ops move, unchanged and in their
    order, into the body of one hip.rocmlir_attention, with the scalar
    constants and the causal mask constant they read. The op stays only when
    describeRockAttention reads its body as one attention that a rocMLIR
    kernel takes; otherwise the body goes back and main_graph is as before.
    hip-fuse-rocmlir-anchor outlines the op as an attention anchor.

    A hip.multi_head_attention that describeRockAttention accepts and that
    writes a tensor.empty gets the unit attribute hip.rocmlir_anchor.
    hip-fuse-rocmlir-anchor outlines it and removes the attribute.

    Every hip.multi_head_attention a kernel can take is chosen. Of the
    attentions in pieces, the pass chooses those for which the kernel pays on
    the target (chooseAttentionKernel, RocMlirAttentionProfit.h): its
    workgroups fill the compute units, and its scores are half precision or,
    in f32, do not fit the last-level cache. A declined attention in pieces
    keeps its ops; `force` chooses every attention in pieces a kernel can
    take. With `report`, the pass appends one JSON line for each attention a
    kernel can take: its sizes, the decision and the reason.

    Before:
      %s = hip.matmul(%ctx) ins(%q, %k) ...
      %m = hip.mul(%ctx) ins(%s, %scale) ...
      %a = hip.add(%ctx) ins(%m, %mask) ...
      %p = hip.miopen.softmax(%ctx) ins(%a) ...
      %y = hip.matmul(%ctx) ins(%p, %v) ...
    After:
      %y = hip.rocmlir_attention(%ctx) ins(%q, %k, %mask, %v) -> ... {
        the five ops and the scale constant
      }
  }];
  let options = [
    Option<"force", "force", "bool", /*default=*/"false",
           "Choose every attention in pieces a rocMLIR kernel can take, "
           "also where the kernel does not pay.">,
    Option<"numCU", "num-cu", "int64_t", /*default=*/"0",
           "The compute units of the target device. 0: not known, and no "
           "attention in pieces is declined for its workgroup count.">,
    Option<"cacheBytes", "cache-bytes", "int64_t", /*default=*/"0",
           "The bytes of the last-level cache of the target GPU. 0: not "
           "known, and no f32 attention in pieces is declined for its score "
           "size.">,
    Option<"report", "report", "std::string", /*default=*/"\"\"",
           "File the decision records are appended to; '-' writes to "
           "stderr, empty writes none.">
  ];
  let dependentDialects = ["mlir::tensor::TensorDialect"];
}

def InlineRocMlirAttentionPass
    : Pass<"hip-inline-rocmlir-attention", "mlir::func::FuncOp"> {
  let summary = "Inline every hip.rocmlir_attention body back into its "
                "function";
  let description = [{
    Replaces each hip.rocmlir_attention op with the ops of its body. With
    hip-fuse-rocmlir-attention before it, the function holds the ops it held
    before the wrapping.
  }];
}

def FuseRocMlirAnchorPass
    : Pass<"hip-fuse-rocmlir-anchor", "mlir::func::FuncOp"> {
  let summary = "Outline each convolution, matmul, gemm and attention "
                "anchor of main_graph with its hip.rocmlir_elementwise "
                "modules into a rocMLIR kernel";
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
    whole and becomes a rock.nongemm kernel. Before that, the ops that give an
    ONNX BOOL as ui8 (compare, and, or, not, cast to BOOL) are grouped with the
    modules and pointwise ops around them; no kernel with an anchor takes
    them. After the outline, a
    matmul or gemm kernel whose only result feeds the A operand of the next
    gemm merges into it when the gemm-elementwise-gemm shape gates pass.
    A hip.multi_head_attention or hip.rocmlir_attention that a rocMLIR
    kernel takes (describeRockAttention) is an anchor too,
    planned by the same steps. Any other hip.multi_head_attention stays a HIP
    op, and every hip.rocmlir_attention that is not outlined is replaced by
    the ops of its body: before the planning when it is no anchor, so its
    products are planned as matmul anchors.
    Only main_graph is changed. Run hip-rocmlir-prepare-quant and
    hip-fuse-rocmlir-elementwise before it.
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
           "Outline a hip.multi_head_attention that the rock.attention "
           "lowering takes into a rocMLIR kernel. False keeps every such "
           "operation a HIP op.">
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "mlir::ub::UBDialect"
  ];
}

def RocMlirChannelsLastPass
    : Pass<"hip-rocmlir-channels-last", "mlir::ModuleOp"> {
  let summary = "Store the tensors passed between rocMLIR convolution kernels "
                "channels-last";
  let description = [{
    Runs on the outlined kernels of main_graph, after hip-fuse-rocmlir-anchor.
    A result of a kernel with one 2-D ungrouped convolution is stored NHWC
    when it is a rank-4 static float tensor of one of `accel-types` (the
    element types the target runs on matrix cores) whose height times width
    is at least `min-spatial`, whose channels fill whole `vector-bytes` loads,
    and which only inputs of other such kernels read (each kernel called
    once). The producer
    kernel returns `hip.transpose {perm = [0, 2, 3, 1]}` of its result, and
    each reader kernel transposes its argument back with perm [0, 3, 1, 2]
    before anything else. rocMLIR lowers both transposes to views of the
    store and the loads, so a reader's convolution gathers channels
    contiguously and no copy runs. `min-spatial` 0 or an empty `accel-types`
    changes nothing.

    `kyxc`: a reader whose convolution reads such a tensor as its input also
    takes its constant filter OHWI (permuted at compile time) and transposes
    it back with perm [0, 3, 1, 2], so rocMLIR loads an NHWC input with a
    KYXC filter. `memory-sources`: also read memory-address carriers (the EP).
  }];
  let options = [
    Option<"minSpatial", "min-spatial", "int64_t", /*default=*/"0",
           "Smallest height times width stored channels-last; 0 is off.">,
    Option<"kyxc", "kyxc", "bool", /*default=*/"false",
           "Pass the constant filter of an NHWC-input reader OHWI">,
    Option<"memorySources", "memory-sources", "bool", /*default=*/"false",
           "Read memory-address hip.constant carriers (live addresses only)">,
    ListOption<"accelTypes", "accel-types", "std::string",
               "Element types the target runs on matrix cores (f16, ...); "
               "only these are stored channels-last">,
    Option<"vectorBytes", "vector-bytes", "int64_t", /*default=*/"16",
           "Bytes of one vector load; channels must fill whole loads">,
    Option<"winogradStore", "winograd-store", "bool", /*default=*/"false",
           "A hip.winograd_conv with a bias and K % 8 == 0, read only by "
           "convolution kernels, stores its result channels-last "
           "(output_nhwc); with a residual, when the residual is "
           "channels-last too">,
    Option<"layoutParams", "layout-params", "std::string",
           /*default=*/"\"none\"",
           "The parameter set winograd-load=params reads: an arch name or a "
           "key of the table in ConvLayoutParams.cpp">,
    Option<"winogradLoad", "winograd-load", "std::string",
           /*default=*/"\"off\"",
           "The shape-class hip.winograd_conv ops that read a channels-last "
           "tensor channels-last (input_nhwc): off; params, the load list "
           "of layout-params; <channels>[:all], at most that many channels "
           "behind a producer that is not a Winograd conv, with :all behind "
           "any">,
    Option<"verbose", "verbose", "bool", /*default=*/"false",
           "Print the conv inputs that stay channels-first, by reason">,
    Option<"winogradViewLoad", "winograd-view-load", "bool",
           /*default=*/"false",
           "A hip.winograd_conv with input_view d2s reads its source "
           "channels-last (input_nhwc)">,
    Option<"padCarrier", "pad-carrier", "bool", /*default=*/"false",
           "A hip.pad with compile-time pads between chain members reads "
           "and writes channels-last">,
    Option<"poolCarrier", "pool-carrier", "bool", /*default=*/"false",
           "A K x K stride-K average or max hip.pool without padding (K 2 "
           "or 4) between chain members reads and writes channels-last "
           "(channels_last = 1)">,
    Option<"resizeCarrier", "resize-carrier", "bool", /*default=*/"false",
           "A static hip.resize of H and W between chain members reads and "
           "writes channels-last">,
    Option<"commuteViews", "commute-views", "bool", /*default=*/"false",
           "A reader's absorbed nearest-upsample view is rebuilt on the "
           "channels-last argument, in front of the NCHW transpose">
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

def MergeConvAddPass
    : Pass<"hip-merge-conv-add", "mlir::func::FuncOp"> {
  let summary = "Run the sum of two convs as one conv of the channel concat of their inputs";
  let description = [{
    A convolution is linear in its input channels:
    `conv(a, Wa, ba) + conv(b, Wb, bb) = conv(concat(a, b), [Wa | Wb], ba + bb)`.
    The pass rewrites a `hip.add` of two ungrouped `hip.conv` results, each
    read by the add alone, with constant filters and biases, a batch of 1 and
    equal kernel shape, pads, dilations and result type, into one conv over
    the channel concat of the two inputs (the `tensor.insert_slice` chain the
    importer writes). Equal strides are kept. Two 1x1 convs without padding
    whose strides differ (the projection shortcut of a residual block) run
    with stride 1 over the inputs sampled at their strides
    (`tensor.extract_slice` with that step).

    The sum is accumulated once, and the bias `ba + bb` is rounded once, so
    the result is not bit-identical to the two convs.

    The pass rewrites every site of that form; nothing is priced. Its guards
    are structural. The concat copies no whole tensor: an input read at
    stride 1 must be one that its producer writes into the concat in place
    (a kernel result of a batch of 1 that no other concat owns). A view, a
    function argument or a constant would be copied, and such a site is left
    alone. An input read through a step view is stored as sampled. The
    channels of each input fill whole `vector-bytes` loads, the type condition
    of a channels-last tensor and of a piece of the concat split: a concat of
    another width could never be stored channels-last and would take an input
    that can out of that layout. The concat and the merged filter stay below
    2^31 bytes, the range of the kernels' 32-bit offsets.

    The pass is the inverse of `hip-split-conv-over-concat`. The conv it
    writes carries the derived mark (`hip.fusion_derived`), which keeps that
    pass from splitting it again, and a conv with the mark is not merged.

    The pass runs first in the rocMLIR fusion passes, before
    `hip-rocmlir-merge-sibling-anchors`, so that it sees the convs of the model and
    not the slices of a merged group.
  }];
  let options = [
    Option<"vectorBytes", "vector-bytes", "int64_t", /*default=*/"16",
           "Each input's channels must fill whole loads of this many bytes; "
           "0: any channel count">,
    Option<"verbose", "verbose", "bool", /*default=*/"false",
           "Print each site: merged, or the guard that keeps it">
  ];
  let dependentDialects = ["mlir::hip::HipDialect",
                           "mlir::tensor::TensorDialect"];
}

def SplitConvOverConcatPass
    : Pass<"hip-split-conv-over-concat", "mlir::func::FuncOp"> {
  let summary = "Run a conv of a two-input channel concat as one conv per input";
  let description = [{
    A convolution is linear in its input channels:
    `conv(concat(a, b), W, bias) = conv(a, W[:, :Ca]) + conv(b, W[:, Ca:], bias)`.
    The pass rewrites an ungrouped fp16 `hip.conv` with a constant filter whose
    input is the channel concat of two static rank-4 tensors (a `hip.concat`
    on axis 1, or the `tensor.insert_slice` chain into `tensor.empty` the
    importer writes) and is the concat's only reader into two convs, each
    with its slice of the filter, and a `hip.add` of their results. The
    concat is never stored; the fusion takes the add, and the activation
    after it, into the second conv's kernel as a residual. The first conv
    (the partial one) is the one that reads the first piece, or the piece
    behind a `hip.resize` when exactly one piece is such an upsample, which
    that conv can then read as a view.

    The partial result is rounded to the element type once more than in the
    single conv, so the result is not bit-identical.

    The split is not priced; its condition is structural. A concat is one
    buffer, which exists channels-first only, so the conv and every other
    reader of the pieces read channels-first. The pass takes a two-piece
    concat of the model when each half can read its producer directly, in
    the layout that producer stores: every piece's channels fill whole
    `vector-bytes` loads, the type condition of a channels-last tensor. Two
    more forms follow from the same split: a half whose piece is an upsample
    reads the source through a view, so the upsampled tensor is never
    written, and a 3x3 half can run as a Winograd conv. With `winograd` (the
    pipeline runs `hip-winograd-conv` after this pass), the partial conv of a
    3x3, stride-1, pad-1 conv that the Winograd gate admits, as a whole or
    for a half, gets a zero bias, so that both halves stay in the Winograd
    shape class.

    With `winograd`, a conv that `hip-winograd-conv` (with the same
    `layout-params`, `channels-last-gate`, `view-read` and
    `view-min-spatial`) would run as a Winograd conv is split only when both
    halves would run as Winograd convs too: a half that the pass refuses (its
    gate, or a piece it does not read, such as a linear resize) would run as
    a direct conv in place of the Winograd conv of the whole. The pass asks
    that pass's own eligibility (winogradConvEligible) about the halves as
    they are after the split.

    The pass is the inverse of `hip-merge-conv-add`. A conv that carries the
    derived mark (`hip.fusion_derived`: written by that pass, or a half of an
    earlier split) is left alone, and both halves of a split get the mark, so
    a site never goes back and forth. With `strip-derived` the pass removes
    every mark of the function when it is done.

    The pass runs after `hip-merge-conv-add` and `hip-rocmlir-merge-sibling-anchors`
    and before `hip-winograd-conv` in the rocMLIR fusion passes, only on
    request.
  }];
  let options = [
    Option<"vectorBytes", "vector-bytes", "int64_t", /*default=*/"16",
           "Each piece's channels must fill whole loads of this many bytes; "
           "0: any channel count">,
    Option<"winograd", "winograd", "bool", /*default=*/"false",
           "hip-winograd-conv runs after this pass: the partial conv of a "
           "conv its gate admits gets a zero bias">,
    Option<"layoutParams", "layout-params", "std::string",
           /*default=*/"\"none\"",
           "The parameter set of the Winograd gate (hip-winograd-conv's "
           "layout-params)">,
    Option<"channelsLastGate", "channels-last-gate", "bool",
           /*default=*/"false",
           "The channels-last layout is on (hip-winograd-conv's "
           "channels-last-gate)">,
    Option<"viewRead", "view-read", "std::string", /*default=*/"\"\"",
           "hip-winograd-conv's view-read: which views a Winograd half can "
           "read in place">,
    Option<"viewMinSpatial", "view-min-spatial", "int64_t", /*default=*/"0",
           "hip-winograd-conv's view-min-spatial">,
    Option<"split", "split", "bool", /*default=*/"true",
           "Split; false: the pass only removes the derived marks "
           "(strip-derived)">,
    Option<"stripDerived", "strip-derived", "bool", /*default=*/"false",
           "Remove the derived marks of the function at the end: this is the "
           "last pass of the conv rewrites around a concat and an add">,
    Option<"verbose", "verbose", "bool", /*default=*/"false",
           "Print each split, and the number of convs split per function">
  ];
  let dependentDialects = ["mlir::hip::HipDialect",
                           "mlir::tensor::TensorDialect"];
}

def WinogradConvPass : Pass<"hip-winograd-conv", "mlir::func::FuncOp"> {
  let summary = "Run eligible fp16 and fp32 3x3 convs as fused Winograd F(2x2, 3x3) kernels";
  let description = [{
    Rewrites a `hip.conv` into a `hip.winograd_conv` when it is fp16, NCHW,
    rank 4 with static shapes, a 3x3 filter that is a model constant, stride
    1, dilation 1, padding 1 on every side and group 1, and when the gate
    (isProfitable) says the Winograd kernel is faster: a channel/spatial-size
    heuristic without the band of large channel counts at small spatial
    sizes, where the tuned rocMLIR conv wins. The gate is data: the clause
    lists of the parameter set that `layout-params` names
    (`ConvLayoutParams.h`). With `channels-last-gate` the set's lists for
    the channels-last layout are read, where the rocMLIR conv reads
    channels-last and the Winograd kernel has channels-last forms; a set
    without them keeps its channels-first gate. A conv whose input is known
    to stay channels-first (a graph input, a concat result, a tensor a concat
    copies or the function returns, a tensor below `view-min-spatial`) is
    judged by the set's channels-first list. A conv that reads an upsample,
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
    group) stays on rocMLIR, and so does one that reads a slice. For fp16 both
    are candidates when the slices are channel slices of a batch-1 tensor, which
    the kernel reads in place. The group also needs a slice that feeds a
    Winograd conv, and a kernel that takes all the pointwise ops in front of the
    slices.

    With `view-read`, a conv in the shape class whose input is the
    DepthToSpace (blocksize 2, DCR) or the nearest 2x upsample of a tensor S,
    directly or through one `hip.leaky_relu`, becomes a `hip.winograd_conv`
    with `input_view` that reads S (the LeakyRelu then runs on S); it takes no
    residual. The view's ops go away when nothing else reads them. A
    DepthToSpace is read in place only when `hip-rocmlir-channels-last` will
    store S channels-last (S is the single-reader result of a conv, C a
    multiple of 8, at least `view-min-spatial` large; a Winograd producer in
    the shape class): from a packed S the read costs twice the loads.

    With `f32`, an fp32 conv is a candidate, for the shapes the fp32
    kernel takes (`WinogradConvOp::isF32Class`) and the set's fp32 gate list.
    It takes the same epilogue, with a residual on any of these shapes. It
    stays on rocMLIR when the direct conv would fuse a pointwise op that the
    Winograd kernel does not: one that alone reads the result and is not part
    of the epilogue, also behind ops that only move elements
    (`ElementMoveOpInterface`), or one that produces the input for this conv
    alone and does not run in the kernel of a conv or matmul above it.

    An fp16 op leaves this pass without a configuration (`waves` 0): the
    compiler later picks the compiled instance by the shape rule
    (pickWinogradInstance). The pass runs first in the rocMLIR fusion passes
    when Winograd is on.
  }];
  let options = [
    Option<"fuseResidual", "fuse-residual", "bool", /*default=*/"true",
           "Take a residual add (with an optional scale before it and an "
           "activation after it) into the op">,
    Option<"viewRead", "view-read", "std::string", /*default=*/"\"\"",
           "Comma-separated kinds of conv inputs the kernel reads in place "
           "from the source of a view: d2s (DepthToSpace, blocksize 2, DCR), "
           "up2 (nearest 2x upsample), and linear (a resize that is not a "
           "repeat view counts as a producer, not a view); 1 or all: every "
           "kind. Empty: a conv behind any of these stays a rocMLIR conv">,
    Option<"viewMinSpatial", "view-min-spatial", "int64_t", /*default=*/"0",
           "The smallest height x width of a d2s source (the channels-last "
           "layout's min-spatial)">,
    Option<"layoutParams", "layout-params", "std::string",
           /*default=*/"\"none\"",
           "The parameter set of the gate: an arch name or a key of the "
           "table in ConvLayoutParams.cpp; none: the set of an arch without "
           "a fit">,
    Option<"channelsLastGate", "channels-last-gate", "bool",
           /*default=*/"false",
           "The channels-last layout is on: the gate reads the set's lists "
           "for that layout">,
    Option<"f16", "f16", "bool", /*default=*/"true",
           "Rewrite fp16 convs. Off on an arch with the fp32 kernel alone">,
    Option<"f32", "f32", "bool", /*default=*/"false",
           "Rewrite fp32 convs, by the set's fp32 gate list">,
    Option<"verbose", "verbose", "bool", /*default=*/"false",
           "Print how many fp32 convs each rule keeps on rocMLIR">
  ];
  let dependentDialects = ["mlir::hip::HipDialect"];
}

#endif // HIP_ROCMLIR_PASSES
