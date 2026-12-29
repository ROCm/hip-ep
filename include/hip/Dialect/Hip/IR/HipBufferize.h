/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_BUFFERIZE_H
#define HIP_BUFFERIZE_H

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OperationSupport.h"

namespace mlir {
namespace hip {

/// A destination-style HIP op's bufferization: each tensor operand its buffer,
/// each result its init's.
inline LogicalResult bufferizeHipDestinationStyleOp(
    Operation *op, RewriterBase &rewriter,
    const bufferization::BufferizationOptions &options,
    bufferization::BufferizationState &state) {
  auto dstOp = cast<DestinationStyleOpInterface>(op);

  SmallVector<Value> newOperands;
  for (OpOperand &operand : op->getOpOperands()) {
    if (isa<TensorType>(operand.get().getType())) {
      FailureOr<Value> buffer =
          getBuffer(rewriter, operand.get(), options, state);
      if (failed(buffer))
        return failure();
      newOperands.push_back(*buffer);
    } else {
      newOperands.push_back(operand.get());
    }
  }

  OperationState newState(op->getLoc(), op->getName().getStringRef());
  newState.addOperands(newOperands);
  newState.addAttributes(op->getAttrs());
  newState.propertiesAttr = op->getPropertiesAsAttribute();
  rewriter.create(newState);

  SmallVector<Value> replacements;
  for (OpResult result : op->getResults()) {
    if (!isa<TensorType>(result.getType())) {
      replacements.push_back(result);
      continue;
    }
    OpOperand *initOperand = dstOp.getTiedOpOperand(result);
    FailureOr<Value> initBuffer =
        getBuffer(rewriter, initOperand->get(), options, state);
    if (failed(initBuffer))
      return failure();
    replacements.push_back(*initBuffer);
  }

  bufferization::replaceOpWithBufferizedValues(rewriter, op, replacements);
  return success();
}

template <typename OpTy, bool readsDestination = true>
struct HipDstBufferizableModel
    : public bufferization::DstBufferizableOpInterfaceExternalModel<
          HipDstBufferizableModel<OpTy, readsDestination>, OpTy> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &operand,
                              const bufferization::AnalysisState &) const {
    return readsDestination ||
           !cast<DestinationStyleOpInterface>(op).isDpsInit(&operand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    return bufferizeHipDestinationStyleOp(op, rewriter, options, state);
  }
};

// hip.set_rows reads its destination and writes its output, the destination
// with rows written: when they are one buffer the kernel only writes the
// rows. Its own read of the destination so never conflicts with its own write
// of the output, and a write into a state the graph already wrote is done in
// place.
struct SetRowsBufferizableModel
    : public bufferization::DstBufferizableOpInterfaceExternalModel<
          SetRowsBufferizableModel, SetRowsOp> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    return bufferizeHipDestinationStyleOp(op, rewriter, options, state);
  }

  bool isNotConflicting(Operation *op, OpOperand *uRead,
                        OpOperand *uConflictingWrite,
                        const bufferization::AnalysisState &) const {
    auto setRows = cast<SetRowsOp>(op);
    return uRead->getOwner() == op && uConflictingWrite->getOwner() == op &&
           uRead == &setRows.getDestinationMutable() &&
           uConflictingWrite == &setRows.getOutputMutable();
  }
};

// Bufferization model for the non-DPS readback ops (hip.readback_dim,
// hip.readback_scalar). Each reads its `scalar` tensor operand (a device
// buffer) and produces a NON-tensor result (index for readback_dim, the
// operand's element type for readback_scalar). So bufferization only rewrites
// the tensor operand to its memref buffer; the result type passes through
// unchanged and nothing aliases the operand. `op->getResult(0).getType()`
// already carries the right result type for either op.
template <typename OpTy>
struct HipReadbackBufferizableModel
    : public bufferization::BufferizableOpInterface::ExternalModel<
          HipReadbackBufferizableModel<OpTy>, OpTy> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }
  bufferization::AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto readback = cast<OpTy>(op);
    FailureOr<Value> scalarBuf =
        getBuffer(rewriter, readback.getScalar(), options, state);
    if (failed(scalarBuf))
      return failure();
    auto newOp =
        OpTy::create(rewriter, op->getLoc(), op->getResult(0).getType(),
                     readback.getCtx(), *scalarBuf);
    bufferization::replaceOpWithBufferizedValues(rewriter, op,
                                                 newOp.getResult());
    return success();
  }
};

inline void
registerHipBufferizableOpInterfaceModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, HipDialect *) {
    ReadbackDimOp::attachInterface<HipReadbackBufferizableModel<ReadbackDimOp>>(
        *ctx);
    ReadbackScalarOp::attachInterface<
        HipReadbackBufferizableModel<ReadbackScalarOp>>(*ctx);
    ConvOp::attachInterface<HipDstBufferizableModel<ConvOp>>(*ctx);
    ConvTransposeOp::attachInterface<HipDstBufferizableModel<ConvTransposeOp>>(
        *ctx);
    WinogradConvOp::attachInterface<HipDstBufferizableModel<WinogradConvOp>>(
        *ctx);
    MatmulOp::attachInterface<HipDstBufferizableModel<MatmulOp>>(*ctx);
    RocMlirOp::attachInterface<HipDstBufferizableModel<RocMlirOp>>(*ctx);
    RmsNormOp::attachInterface<HipDstBufferizableModel<RmsNormOp>>(*ctx);
    SkipRmsNormOp::attachInterface<HipDstBufferizableModel<SkipRmsNormOp>>(
        *ctx);
    SkipLayerNormOp::attachInterface<HipDstBufferizableModel<SkipLayerNormOp>>(
        *ctx);
    RopeOp::attachInterface<HipDstBufferizableModel<RopeOp>>(*ctx);
    MRotaryEmbeddingOp::attachInterface<
        HipDstBufferizableModel<MRotaryEmbeddingOp>>(*ctx);
    MiopenAddOp::attachInterface<HipDstBufferizableModel<MiopenAddOp>>(*ctx);
    AddOp::attachInterface<HipDstBufferizableModel<AddOp>>(*ctx);
    MulOp::attachInterface<HipDstBufferizableModel<MulOp>>(*ctx);
    MiopenSoftmaxOp::attachInterface<HipDstBufferizableModel<MiopenSoftmaxOp>>(
        *ctx);
    TransposeOp::attachInterface<HipDstBufferizableModel<TransposeOp>>(*ctx);
    ReverseOp::attachInterface<HipDstBufferizableModel<ReverseOp>>(*ctx);
    ConcatOp::attachInterface<HipDstBufferizableModel<ConcatOp>>(*ctx);
    GatherOp::attachInterface<HipDstBufferizableModel<GatherOp>>(*ctx);
    GatherElementsOp::attachInterface<
        HipDstBufferizableModel<GatherElementsOp>>(*ctx);
    TopKOp::attachInterface<HipDstBufferizableModel<TopKOp>>(*ctx);
    ArgMaxOp::attachInterface<HipDstBufferizableModel<ArgMaxOp>>(*ctx);
    ScatterElementsOp::attachInterface<
        HipDstBufferizableModel<ScatterElementsOp>>(*ctx);
    CompressOp::attachInterface<HipDstBufferizableModel<CompressOp>>(*ctx);
    OneHotOp::attachInterface<HipDstBufferizableModel<OneHotOp>>(*ctx);
    RangeOp::attachInterface<HipDstBufferizableModel<RangeOp>>(*ctx);
    SiluOp::attachInterface<HipDstBufferizableModel<SiluOp>>(*ctx);
    ScaleOp::attachInterface<HipDstBufferizableModel<ScaleOp>>(*ctx);
    GqaOp::attachInterface<HipDstBufferizableModel<GqaOp>>(*ctx);
    PagedAttentionOp::attachInterface<
        HipDstBufferizableModel<PagedAttentionOp>>(*ctx);
    MlaAttentionOp::attachInterface<HipDstBufferizableModel<MlaAttentionOp>>(
        *ctx);
    SparsePagedAttentionOp::attachInterface<
        HipDstBufferizableModel<SparsePagedAttentionOp>>(*ctx);
    GqaCachedOp::attachInterface<HipDstBufferizableModel<GqaCachedOp>>(*ctx);
    CastOp::attachInterface<HipDstBufferizableModel<CastOp>>(*ctx);
    SigmoidOp::attachInterface<HipDstBufferizableModel<SigmoidOp>>(*ctx);
    TanhOp::attachInterface<HipDstBufferizableModel<TanhOp>>(*ctx);
    SoftplusOp::attachInterface<HipDstBufferizableModel<SoftplusOp>>(*ctx);
    GeluOp::attachInterface<HipDstBufferizableModel<GeluOp>>(*ctx);
    BiasGeluOp::attachInterface<HipDstBufferizableModel<BiasGeluOp>>(*ctx);
    FastGeluOp::attachInterface<HipDstBufferizableModel<FastGeluOp>>(*ctx);
    PReluOp::attachInterface<HipDstBufferizableModel<PReluOp>>(*ctx);
    LeakyReluOp::attachInterface<HipDstBufferizableModel<LeakyReluOp>>(*ctx);
    LRNOp::attachInterface<HipDstBufferizableModel<LRNOp>>(*ctx);
    TriluOp::attachInterface<HipDstBufferizableModel<TriluOp>>(*ctx);
    SwishOp::attachInterface<HipDstBufferizableModel<SwishOp>>(*ctx);
    PowOp::attachInterface<HipDstBufferizableModel<PowOp>>(*ctx);
    SwigluOp::attachInterface<HipDstBufferizableModel<SwigluOp>>(*ctx);
    ScaledMaskedSoftmaxOp::attachInterface<
        HipDstBufferizableModel<ScaledMaskedSoftmaxOp>>(*ctx);
    GegluOp::attachInterface<HipDstBufferizableModel<GegluOp>>(*ctx);
    QuantizeQ8_1Op::attachInterface<HipDstBufferizableModel<QuantizeQ8_1Op>>(
        *ctx);
    QuantizeQ8_1RowScaledOp::attachInterface<
        HipDstBufferizableModel<QuantizeQ8_1RowScaledOp>>(*ctx);
    SkipRmsNormQ8_1Op::attachInterface<
        HipDstBufferizableModel<SkipRmsNormQ8_1Op>>(*ctx);
    RmsNormQ8_1Op::attachInterface<HipDstBufferizableModel<RmsNormQ8_1Op>>(
        *ctx);
    RowProgramOp::attachInterface<HipDstBufferizableModel<RowProgramOp>>(*ctx);
    Q40MatmulNBitsOp::attachInterface<
        HipDstBufferizableModel<Q40MatmulNBitsOp>>(*ctx);
    KQuantMatmulOp::attachInterface<HipDstBufferizableModel<KQuantMatmulOp>>(
        *ctx);
    KQuantMatmulQ8_1Op::attachInterface<
        HipDstBufferizableModel<KQuantMatmulQ8_1Op>>(*ctx);
    GgmlDenseMatmulOp::attachInterface<
        HipDstBufferizableModel<GgmlDenseMatmulOp>>(*ctx);
    KQuantSwigluQ8_1Op::attachInterface<
        HipDstBufferizableModel<KQuantSwigluQ8_1Op>>(*ctx);
    KQuantMulMatIdQ8_1Op::attachInterface<
        HipDstBufferizableModel<KQuantMulMatIdQ8_1Op>>(*ctx);
    KQuantMulMatIdSwigluQ8_1Op::attachInterface<
        HipDstBufferizableModel<KQuantMulMatIdSwigluQ8_1Op>>(*ctx);
    KQuantMulMatIdWeightedSumQ8_1Op::attachInterface<
        HipDstBufferizableModel<KQuantMulMatIdWeightedSumQ8_1Op>>(*ctx);
    GatedDeltaNetGgmlOp::attachInterface<
        HipDstBufferizableModel<GatedDeltaNetGgmlOp>>(*ctx);
    GatedDeltaNetGgmlCacheOp::attachInterface<
        HipDstBufferizableModel<GatedDeltaNetGgmlCacheOp>>(*ctx);
    KQuantGetRowsOp::attachInterface<HipDstBufferizableModel<KQuantGetRowsOp>>(
        *ctx);
    SsmConvGgmlCacheOp::attachInterface<
        HipDstBufferizableModel<SsmConvGgmlCacheOp>>(*ctx);
    SetRowsOp::attachInterface<SetRowsBufferizableModel>(*ctx);
    HeadNormRopeOp::attachInterface<HipDstBufferizableModel<HeadNormRopeOp>>(
        *ctx);
    SsmScanOp::attachInterface<HipDstBufferizableModel<SsmScanOp>>(*ctx);
    GatedDeltaNetGgmlPackedOp::attachInterface<
        HipDstBufferizableModel<GatedDeltaNetGgmlPackedOp>>(*ctx);
    KQuantMatmulQ8_1PartsOp::attachInterface<
        HipDstBufferizableModel<KQuantMatmulQ8_1PartsOp>>(*ctx);
    LightningIndexerOp::attachInterface<
        HipDstBufferizableModel<LightningIndexerOp>>(*ctx);
    SelectTopKOp::attachInterface<HipDstBufferizableModel<SelectTopKOp>>(*ctx);
    TopKMaskOp::attachInterface<HipDstBufferizableModel<TopKMaskOp>>(*ctx);
    MoeRouteOp::attachInterface<HipDstBufferizableModel<MoeRouteOp>>(*ctx);
    StridedGatherOp::attachInterface<HipDstBufferizableModel<StridedGatherOp>>(
        *ctx);
    MoeRouteOp::attachInterface<HipDstBufferizableModel<MoeRouteOp>>(*ctx);
    SsmScanOp::attachInterface<HipDstBufferizableModel<SsmScanOp>>(*ctx);
    TokenMajorGqaOp::attachInterface<HipDstBufferizableModel<TokenMajorGqaOp>>(
        *ctx);
    ResizeOp::attachInterface<HipDstBufferizableModel<ResizeOp>>(*ctx);
    GridSampleOp::attachInterface<HipDstBufferizableModel<GridSampleOp>>(*ctx);
    RoiAlignOp::attachInterface<HipDstBufferizableModel<RoiAlignOp>>(*ctx);
    GlobalPoolOp::attachInterface<HipDstBufferizableModel<GlobalPoolOp>>(*ctx);
    ReciprocalOp::attachInterface<HipDstBufferizableModel<ReciprocalOp>>(*ctx);
    SqrtOp::attachInterface<HipDstBufferizableModel<SqrtOp>>(*ctx);
    PoolOp::attachInterface<HipDstBufferizableModel<PoolOp>>(*ctx);
    SubOp::attachInterface<HipDstBufferizableModel<SubOp>>(*ctx);
    ReduceSumOp::attachInterface<HipDstBufferizableModel<ReduceSumOp>>(*ctx);
    ReduceMaxOp::attachInterface<HipDstBufferizableModel<ReduceMaxOp>>(*ctx);
    ReduceMinOp::attachInterface<HipDstBufferizableModel<ReduceMinOp>>(*ctx);
    ReduceMeanOp::attachInterface<HipDstBufferizableModel<ReduceMeanOp>>(*ctx);
    ReduceL2Op::attachInterface<HipDstBufferizableModel<ReduceL2Op>>(*ctx);
    PackedMatmulOp::attachInterface<
        HipDstBufferizableModel<PackedMatmulOp, /*readsDestination=*/false>>(
        *ctx);
    MatMulNBitsOp::attachInterface<HipDstBufferizableModel<MatMulNBitsOp>>(
        *ctx);
    MatMulNBitsHcPreMixOp::attachInterface<
        HipDstBufferizableModel<MatMulNBitsHcPreMixOp>>(*ctx);
    DequantBnb4Op::attachInterface<HipDstBufferizableModel<DequantBnb4Op>>(
        *ctx);
    MatMulNBitsGroupOp::attachInterface<
        HipDstBufferizableModel<MatMulNBitsGroupOp>>(*ctx);
    QMoEOp::attachInterface<HipDstBufferizableModel<QMoEOp>>(*ctx);
    QMoEAmdOp::attachInterface<HipDstBufferizableModel<QMoEAmdOp>>(*ctx);
    GatherBlockQuantizedOp::attachInterface<
        HipDstBufferizableModel<GatherBlockQuantizedOp>>(*ctx);
    QuantizeLinearOp::attachInterface<
        HipDstBufferizableModel<QuantizeLinearOp>>(*ctx);
    DequantizeLinearOp::attachInterface<
        HipDstBufferizableModel<DequantizeLinearOp>>(*ctx);
    CausalConvWithStateOp::attachInterface<
        HipDstBufferizableModel<CausalConvWithStateOp>>(*ctx);
    VarlenCausalConvWithStateOp::attachInterface<
        HipDstBufferizableModel<VarlenCausalConvWithStateOp>>(*ctx);
    NGramHashMappingOp::attachInterface<
        HipDstBufferizableModel<NGramHashMappingOp>>(*ctx);
    GemmOp::attachInterface<HipDstBufferizableModel<GemmOp>>(*ctx);
    WhereOp::attachInterface<HipDstBufferizableModel<WhereOp>>(*ctx);
    LinearAttentionOp::attachInterface<
        HipDstBufferizableModel<LinearAttentionOp>>(*ctx);
    GatedDeltaNetOp::attachInterface<HipDstBufferizableModel<GatedDeltaNetOp>>(
        *ctx);
    DynamicSparseAttentionOp::attachInterface<
        HipDstBufferizableModel<DynamicSparseAttentionOp>>(*ctx);
    SparseAttentionIndexerOp::attachInterface<
        HipDstBufferizableModel<SparseAttentionIndexerOp>>(*ctx);
    PackedSparseAttentionIndexerOp::attachInterface<
        HipDstBufferizableModel<PackedSparseAttentionIndexerOp>>(*ctx);
    LayerNormOp::attachInterface<HipDstBufferizableModel<LayerNormOp>>(*ctx);
    InstanceNormOp::attachInterface<HipDstBufferizableModel<InstanceNormOp>>(
        *ctx);
    BatchNormOp::attachInterface<HipDstBufferizableModel<BatchNormOp>>(*ctx);
    GroupNormOp::attachInterface<HipDstBufferizableModel<GroupNormOp>>(*ctx);
    GatedRmsNormOp::attachInterface<HipDstBufferizableModel<GatedRmsNormOp>>(
        *ctx);
    EngramGateOp::attachInterface<HipDstBufferizableModel<EngramGateOp>>(*ctx);
    HyperConnectionPreMixOp::attachInterface<
        HipDstBufferizableModel<HyperConnectionPreMixOp>>(*ctx);
    HyperConnectionUpPreMixOp::attachInterface<
        HipDstBufferizableModel<HyperConnectionUpPreMixOp>>(*ctx);
    HyperConnectionPostMixOp::attachInterface<
        HipDstBufferizableModel<HyperConnectionPostMixOp>>(*ctx);
    HyperConnectionPostMixNormOp::attachInterface<
        HipDstBufferizableModel<HyperConnectionPostMixNormOp>>(*ctx);
    MinOp::attachInterface<HipDstBufferizableModel<MinOp>>(*ctx);
    MaxOp::attachInterface<HipDstBufferizableModel<MaxOp>>(*ctx);
    AbsOp::attachInterface<HipDstBufferizableModel<AbsOp>>(*ctx);
    NegOp::attachInterface<HipDstBufferizableModel<NegOp>>(*ctx);
    EqualOp::attachInterface<HipDstBufferizableModel<EqualOp>>(*ctx);
    DivOp::attachInterface<HipDstBufferizableModel<DivOp>>(*ctx);
    IsNaNOp::attachInterface<HipDstBufferizableModel<IsNaNOp>>(*ctx);
    NotOp::attachInterface<HipDstBufferizableModel<NotOp>>(*ctx);
    BitwiseAndOp::attachInterface<HipDstBufferizableModel<BitwiseAndOp>>(*ctx);
    BitwiseOrOp::attachInterface<HipDstBufferizableModel<BitwiseOrOp>>(*ctx);
    BitwiseXorOp::attachInterface<HipDstBufferizableModel<BitwiseXorOp>>(*ctx);
    BitwiseNotOp::attachInterface<HipDstBufferizableModel<BitwiseNotOp>>(*ctx);
    OrOp::attachInterface<HipDstBufferizableModel<OrOp>>(*ctx);
    AndOp::attachInterface<HipDstBufferizableModel<AndOp>>(*ctx);
    CosOp::attachInterface<HipDstBufferizableModel<CosOp>>(*ctx);
    ErfOp::attachInterface<HipDstBufferizableModel<ErfOp>>(*ctx);
    SinOp::attachInterface<HipDstBufferizableModel<SinOp>>(*ctx);
    CeilOp::attachInterface<HipDstBufferizableModel<CeilOp>>(*ctx);
    RoundOp::attachInterface<HipDstBufferizableModel<RoundOp>>(*ctx);
    AtanOp::attachInterface<HipDstBufferizableModel<AtanOp>>(*ctx);
    FloorOp::attachInterface<HipDstBufferizableModel<FloorOp>>(*ctx);
    ExpOp::attachInterface<HipDstBufferizableModel<ExpOp>>(*ctx);
    LogOp::attachInterface<HipDstBufferizableModel<LogOp>>(*ctx);
    CumSumOp::attachInterface<HipDstBufferizableModel<CumSumOp>>(*ctx);
    PadOp::attachInterface<HipDstBufferizableModel<PadOp>>(*ctx);
    TileOp::attachInterface<HipDstBufferizableModel<TileOp>>(*ctx);
    ExpandOp::attachInterface<HipDstBufferizableModel<ExpandOp>>(*ctx);
    ReduceProdOp::attachInterface<HipDstBufferizableModel<ReduceProdOp>>(*ctx);
    LessOp::attachInterface<HipDstBufferizableModel<LessOp>>(*ctx);
    GatherNDOp::attachInterface<HipDstBufferizableModel<GatherNDOp>>(*ctx);
    SignOp::attachInterface<HipDstBufferizableModel<SignOp>>(*ctx);
    ModOp::attachInterface<HipDstBufferizableModel<ModOp>>(*ctx);
    SliceOp::attachInterface<HipDstBufferizableModel<SliceOp>>(*ctx);
    ScatterNDOp::attachInterface<HipDstBufferizableModel<ScatterNDOp>>(*ctx);
    TensorScatterOp::attachInterface<HipDstBufferizableModel<TensorScatterOp>>(
        *ctx);
    MultiHeadAttentionOp::attachInterface<
        HipDstBufferizableModel<MultiHeadAttentionOp>>(*ctx);
    NonZeroOp::attachInterface<HipDstBufferizableModel<NonZeroOp>>(*ctx);
    NonMaxSuppressionOp::attachInterface<
        HipDstBufferizableModel<NonMaxSuppressionOp>>(*ctx);
    SizeOp::attachInterface<HipDstBufferizableModel<SizeOp>>(*ctx);
    LoopOp::attachInterface<HipDstBufferizableModel<LoopOp>>(*ctx);
    ScanOp::attachInterface<HipDstBufferizableModel<ScanOp>>(*ctx);
    ReduceProductOp::attachInterface<HipDstBufferizableModel<ReduceProductOp>>(
        *ctx);
    QAddOp::attachInterface<HipDstBufferizableModel<QAddOp>>(*ctx);
    QMulOp::attachInterface<HipDstBufferizableModel<QMulOp>>(*ctx);
    QMatMulOp::attachInterface<HipDstBufferizableModel<QMatMulOp>>(*ctx);
    QGemmOp::attachInterface<HipDstBufferizableModel<QGemmOp>>(*ctx);
    QConvOp::attachInterface<HipDstBufferizableModel<QConvOp>>(*ctx);
    QLinearConvOp::attachInterface<HipDstBufferizableModel<QLinearConvOp>>(
        *ctx);
    QLinearMatMulOp::attachInterface<HipDstBufferizableModel<QLinearMatMulOp>>(
        *ctx);
    QLpNormalizationOp::attachInterface<
        HipDstBufferizableModel<QLpNormalizationOp>>(*ctx);
    QSigmoidOp::attachInterface<HipDstBufferizableModel<QSigmoidOp>>(*ctx);
    // hip.random_normal_like is a DPS op. Without this model one-shot-bufferize
    // aborts with "op was not bufferized" and attributes the failure to the
    // ONNX source location inherited by the lowered op.
    RandomNormalLikeOp::attachInterface<
        HipDstBufferizableModel<RandomNormalLikeOp>>(*ctx);
    // hip.if is a DPS control-flow op (getDpsInitsMutable, results alias
    // o_init) just like hip.loop. Without this model one-shot-bufferize aborts
    // with "op was not bufferized: hip.if" for any graph containing onnx.If,
    // which is silent CPU fallback at the EP. The hip.if->llvm LIT test starts
    // from the post-bufferize memref form, so the gap is invisible there.
    IfOp::attachInterface<HipDstBufferizableModel<IfOp>>(*ctx);
  });
}

} // namespace hip
} // namespace mlir

#endif // HIP_BUFFERIZE_H
