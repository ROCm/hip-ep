/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- OnnxToHipUtils.h - Shared helpers for ONNX-to-HIP patterns --------===//
//
// Shared utility functions and forward declarations used by per-operator
// conversion files.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_CONVERSION_ONNXTOHIP_UTILS_H
#define HIP_CONVERSION_ONNXTOHIP_UTILS_H

#include "ReadbackScalar.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Conversion/OnnxToHip/Passes.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/datatype_abi.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <optional>

#define DEBUG_TYPE "convert-onnx-to-hip"

namespace mlir {
namespace hip {

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Create a tensor.empty for a DPS init operand.  Dynamic dimension sizes
/// are extracted from \p source using tensor.dim at each dynamic index.
/// Suitable for ops where the output shape aligns positionally with one input
/// (e.g., softmax, element-wise).
inline mlir::Value createEmptyTensor(mlir::OpBuilder &builder,
                                     mlir::Location loc,
                                     mlir::RankedTensorType resultType,
                                     mlir::Value source) {
  llvm::SmallVector<mlir::Value> dynSizes;
  for (int64_t dimIdx : llvm::seq<int64_t>(resultType.getRank())) {
    if (resultType.isDynamicDim(dimIdx))
      dynSizes.push_back(
          mlir::tensor::DimOp::create(builder, loc, source, dimIdx));
  }
  return mlir::tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                       resultType.getElementType(), dynSizes);
}

/// hip.rope derives the head size of a 3D [batch, seq, hidden] input from a
/// static hidden. A RotaryEmbedding without rotary_embedding_dim rotates whole
/// heads, so its hidden is num_heads * rotary_dim even when shape inference
/// left it dynamic. Casts a rank-3 \p input whose hidden is dynamic to
/// \p hidden and returns \p resultType filled the same way.
inline mlir::RankedTensorType
castRopeHiddenToStatic(mlir::OpBuilder &builder, mlir::Location loc,
                       mlir::Value &input, mlir::RankedTensorType resultType,
                       int64_t hidden) {
  auto fill = [hidden](mlir::RankedTensorType type) {
    if (!type || type.getRank() != 3 || !type.isDynamicDim(2))
      return type;
    llvm::SmallVector<int64_t> shape(type.getShape());
    shape[2] = hidden;
    return mlir::RankedTensorType::get(shape, type.getElementType(),
                                       type.getEncoding());
  };
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  if (auto staticInput = fill(inputType); staticInput != inputType)
    input = mlir::tensor::CastOp::create(builder, loc, staticInput, input);
  return fill(resultType);
}

/// FuseRocMlirAnchorPass outlines anchors only from @main_graph's entry
/// block. A hip.quant_conv or hip.quant_matmul left in any other function,
/// including an outlined Loop, Scan, or If body, has no lowering.
inline bool inMainGraphEntry(mlir::Operation *op) {
  auto func = op->getParentOfType<mlir::func::FuncOp>();
  return func && func.getSymName() == "main_graph" && !func.getBody().empty() &&
         op->getBlock() == &func.getBody().front();
}

/// True when every element of a constant 8-bit zero point is the rebase
/// offset (128 for ui8, 0 for i8), so its correction term is the zero tensor.
/// The payload may be inline or file-backed, as for any importer-externalized
/// initializer. A non-constant zero point, or one whose data cannot be read
/// (including a memory-backed one), is not known to be zero.
inline bool rebasedZeroPointIsZero(mlir::Value zp) {
  auto cst = zp.getDefiningOp<mlir::hip::ConstantOp>();
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(zp.getType());
  if (!cst || !type || !type.hasStaticShape())
    return false;
  const mlir::Type elem = type.getElementType();
  const bool ui8 = elem.isUnsignedInteger(8);
  if (!ui8 && !elem.isSignlessInteger(8))
    return false;
  mlir::FailureOr<mlir::DenseElementsAttr> attr =
      mlir::hip::readConstantData(cst, type);
  if (mlir::failed(attr))
    return false;
  for (const llvm::APInt &value : attr->getValues<llvm::APInt>()) {
    const int64_t n =
        ui8 ? static_cast<int64_t>(value.getZExtValue()) : value.getSExtValue();
    if (n != (ui8 ? 128 : 0))
      return false;
  }
  return true;
}

/// Largest number of elements an integer lowering reads from a constant
/// operand to fold its zero-point terms at compile time, and the largest
/// constant it materializes in place of a runtime rebase or broadcast.
/// Beyond it the lowering keeps the runtime ops.
inline constexpr int64_t kMaxFoldedIntegerElements = int64_t{1} << 26;

/// Elements of a constant 8-bit integer tensor, zero-extended for ui8 and
/// sign-extended for signless i8. The payload may be inline or file-backed.
/// Returns nullopt for a non-constant, a memory-backed or unreadable payload,
/// a non-8-bit element type, a dynamic shape, or more than
/// kMaxFoldedIntegerElements elements, so the caller keeps its runtime path.
inline std::optional<llvm::SmallVector<int16_t>>
readConstantInts8(mlir::Value value) {
  auto cst = value.getDefiningOp<mlir::hip::ConstantOp>();
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!cst || !type || !type.hasStaticShape() ||
      type.getNumElements() > kMaxFoldedIntegerElements)
    return std::nullopt;
  const mlir::Type elem = type.getElementType();
  const bool ui8 = elem.isUnsignedInteger(8);
  if (!ui8 && !elem.isSignlessInteger(8))
    return std::nullopt;
  mlir::FailureOr<mlir::DenseElementsAttr> attr =
      mlir::hip::readConstantData(cst, type);
  if (mlir::failed(attr))
    return std::nullopt;
  llvm::SmallVector<int16_t> out;
  out.reserve(type.getNumElements());
  for (const llvm::APInt &v : attr->getValues<llvm::APInt>())
    out.push_back(static_cast<int16_t>(
        ui8 ? static_cast<int64_t>(v.getZExtValue()) : v.getSExtValue()));
  if (static_cast<int64_t>(out.size()) != type.getNumElements())
    return std::nullopt;
  return out;
}

/// A constant that kernels can read.
///
/// An arith.constant bufferizes to a global in host memory. The
/// hip-materialize-host-scalars pass moves that to memory the GPU can read only
/// up to kMaxHostScalarElements elements, so a larger one must be a
/// hip.constant, which is uploaded to the device. A tiny one stays an
/// arith.constant: shape arithmetic on the host folds and reads it.
///
/// This needs an externalize-min-num-elements of at most
/// kMaxHostScalarElements + 1 (the provider uses 1): hip-externalize-constants
/// turns a smaller hip.constant back into an arith.constant.
inline mlir::Value createTensorConstant(mlir::OpBuilder &builder,
                                        mlir::Location loc,
                                        mlir::DenseElementsAttr value) {
  if (value.getNumElements() <= kMaxHostScalarElements)
    return mlir::arith::ConstantOp::create(builder, loc, value);
  return mlir::hip::ConstantOp::create(
      builder, loc, mlir::cast<mlir::RankedTensorType>(value.getType()), value);
}

/// A hip.constant of \p type holding \p values (row-major). \p type must be a
/// static ranked tensor with \p values.size() elements of an integer type.
template <typename T>
inline mlir::Value
createIntConstant(mlir::OpBuilder &builder, mlir::Location loc,
                  mlir::RankedTensorType type, llvm::ArrayRef<T> values) {
  const unsigned width = type.getElementType().getIntOrFloatBitWidth();
  llvm::SmallVector<llvm::APInt> elements;
  elements.reserve(values.size());
  for (T value : values)
    elements.push_back(
        llvm::APInt(width, static_cast<uint64_t>(static_cast<int64_t>(value)),
                    /*isSigned=*/true));
  return mlir::hip::ConstantOp::create(
      builder, loc, type, mlir::DenseElementsAttr::get(type, elements));
}

/// Resolve the ranked result type of an ONNX reduction op (ReduceMax / Sum /
/// Mean / Prod / ...).
///
/// Usually this is just the op's own result type. The ONNX importer can,
/// however, leave a reduction result UNRANKED (`tensor<*xT>`) when the input
/// carries dynamic symbolic dims and the axes are not explicit -- e.g. Phi's
/// `ReduceMax(position_ids)` feeding `GreaterOrEqual`. A bare
/// `mlir::cast<RankedTensorType>` on an unranked type is unchecked in release
/// builds and dereferences garbage -> crash. In that case, infer the result
/// type from the (ranked) input + statically-known reduced axes + keepdims,
/// per ONNX reduction shape semantics:
///   keepdims=1: reduced axes become size 1, other dims preserved.
///   keepdims=0: reduced axes are dropped.
///
/// \p reducedAxes          reduced axis indices (may be negative; normalized
///                         here). For the all-axes default the caller passes
///                         every axis; for a noop (empty axes) it passes none.
/// \p axesStaticallyKnown  false when axes are only known at runtime, in which
///                         case an unranked result cannot be inferred.
/// Returns failure only when the result is unranked AND cannot be inferred
/// (unranked/absent input type, or runtime-only axes).
inline mlir::FailureOr<mlir::RankedTensorType>
inferReduceResultType(mlir::Operation *op, mlir::Value data,
                      llvm::ArrayRef<int64_t> reducedAxes,
                      bool axesStaticallyKnown, int64_t keepdims) {
  if (auto ranked =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType()))
    return ranked;
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
  if (!inputType || !axesStaticallyKnown)
    return mlir::failure();
  int64_t rank = inputType.getRank();
  llvm::SmallVector<bool> reduced(rank, false);
  for (int64_t a : reducedAxes)
    reduced[a < 0 ? a + rank : a] = true;
  llvm::SmallVector<int64_t> outShape;
  for (int64_t i = 0; i < rank; ++i) {
    if (reduced[i]) {
      if (keepdims)
        outShape.push_back(1);
    } else {
      outShape.push_back(inputType.getDimSize(i));
    }
  }
  return mlir::RankedTensorType::get(outShape, inputType.getElementType());
}

/// `reduced_axes` for a hip.reduce_* whose `axes` is a compile-time constant:
/// normalized, sorted and unique. Empty axes mean every axis, or none under
/// noop_with_empty_axes. Null when `data` is unranked or `axes` is not
/// constant.
inline mlir::DenseI64ArrayAttr
getConstantReducedAxesAttr(mlir::Builder &builder, mlir::Value data,
                           mlir::Value axes, int64_t noopWithEmptyAxes) {
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
  if (!inputType) {
    return nullptr;
  }
  llvm::SmallVector<int64_t> list;
  if (!matchConstantIntTensor(axes, list)) {
    mlir::Operation *def = axes.getDefiningOp();
    auto dense =
        def ? def->getAttrOfType<mlir::DenseIntElementsAttr>("value") : nullptr;
    if (!dense) {
      return nullptr;
    }
    for (const llvm::APInt &v : dense.getValues<llvm::APInt>()) {
      list.push_back(v.getSExtValue());
    }
  }
  int64_t rank = inputType.getRank();
  if (list.empty() && noopWithEmptyAxes == 0) {
    llvm::append_range(list, llvm::seq<int64_t>(0, rank));
  }
  for (int64_t &axis : list) {
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || axis >= rank) {
      return nullptr;
    }
  }
  llvm::sort(list);
  list.erase(std::unique(list.begin(), list.end()), list.end());
  return builder.getDenseI64ArrayAttr(list);
}

/// Map an MLIR element type onto the HIPDNN_EP_DATATYPE_* enum that runtime
/// wrappers take as an `input_data_type` argument. Only the subset needed by
/// the converters that scan a raw buffer (hip.nonzero, and the Compress
/// selected-count scan built on top of it) is enumerated; any other element
/// type returns HIPDNN_EP_DATATYPE_UNSUPPORTED so the caller fails conversion
/// explicitly instead of silently mis-classifying the buffer.
inline int64_t getHipdnnInputDataType(mlir::Type elemType) {
  if (elemType.isF32())
    return HIPDNN_EP_DATATYPE_FLOAT;
  if (elemType.isF16())
    return HIPDNN_EP_DATATYPE_HALF;
  if (elemType.isInteger(32))
    return HIPDNN_EP_DATATYPE_INT32;
  if (elemType.isInteger(64))
    return HIPDNN_EP_DATATYPE_INT64;
  if (elemType.isUnsignedInteger(8))
    return HIPDNN_EP_DATATYPE_UINT8; // ORT bool, ui8
  if (elemType.isInteger(1) || elemType.isSignedInteger(8) ||
      elemType.isSignlessInteger(8))
    return HIPDNN_EP_DATATYPE_INT8; // bool/i1, signed/signless i8
  return HIPDNN_EP_DATATYPE_UNSUPPORTED;
}

//===----------------------------------------------------------------------===//
// ONNX INT4 / UINT4 packing
//
// Both import as an 8-bit MLIR type at the LOGICAL element count, so the
// element type keeps the signedness but cannot express the width, and the
// buffer holds only ceil(numel/2) bytes -- two values per byte, low nibble
// first, over the flattened row-major sequence. `packed_int4` is how that
// width travels from wherever it is still observable to the QDQ converters.
//
// Constant lowering is the only producer of the marker, and it can only reach
// DequantizeLinear: a packed buffer is observable there as a halved backing
// size, whereas a QuantizeLinear writing 4-bit output looks identical to one
// writing 8-bit. The quantize side of the pipeline understands the marker end
// to end but nothing stamps it yet.
//===----------------------------------------------------------------------===//

/// Marks a QuantizeLinear / DequantizeLinear whose quantized side is packed.
constexpr llvm::StringLiteral kPackedInt4Attr = "packed_int4";

/// Lower a variadic ONNX operation to a chain of binary HIP operations.
/// Use each pair's broadcast shape for its intermediate result type.
/// Keep the imported result type at the final step.
/// On failure, leave the IR unchanged.
template <typename HipOpTy>
mlir::LogicalResult
lowerVariadicBroadcastChain(mlir::Operation *op,
                            mlir::PatternRewriter &rewriter) {
  llvm::StringRef opName = op->getName().getStringRef();
  unsigned numInputs = op->getNumOperands();
  if (numInputs == 0)
    return rewriter.notifyMatchFailure(op, llvm::Twine(opName) +
                                               " requires at least 1 input");

  if (op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(op, llvm::Twine(opName) +
                                               " requires exactly 1 result");
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return rewriter.notifyMatchFailure(op, llvm::Twine(opName) +
                                               " requires a ranked result");

  llvm::SmallVector<mlir::RankedTensorType> inputTypes;
  inputTypes.reserve(numInputs);
  for (mlir::Value input : op->getOperands()) {
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, llvm::Twine(opName) +
                                                 " requires ranked inputs");
    if (inputType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, llvm::Twine(opName) +
                  " requires homogeneous input and result element types");
    inputTypes.push_back(inputType);
  }

  if (numInputs == 1) {
    if (!isResultTypeCompatibleWithInferredShape(resultType,
                                                 inputTypes.front().getShape()))
      return rewriter.notifyMatchFailure(
          op, llvm::Twine(opName) +
                  " result type is incompatible with the input shape");
    mlir::Value replacement = op->getOperand(0);
    if (replacement.getType() != resultType)
      replacement = mlir::tensor::CastOp::create(rewriter, op->getLoc(),
                                                 resultType, replacement)
                        .getResult();
    rewriter.replaceOp(op, replacement);
    return mlir::success();
  }

  mlir::Location loc = op->getLoc();

  // Check all static shapes before creating operations.
  llvm::SmallVector<llvm::SmallVector<int64_t>> stepStaticShapes;
  llvm::SmallVector<int64_t> accumulatedShape(inputTypes.front().getShape());
  for (unsigned i : llvm::seq<unsigned>(1, numInputs)) {
    llvm::SmallVector<llvm::ArrayRef<int64_t>> pairShapes{
        accumulatedShape, inputTypes[i].getShape()};
    auto stepShape = mlir::hip::inferBroadcastShape(
        pairShapes, [&]() { return op->emitError(); });
    if (mlir::failed(stepShape))
      return mlir::failure();
    accumulatedShape.assign(stepShape->begin(), stepShape->end());
    stepStaticShapes.push_back(*stepShape);
  }
  if (!isResultTypeCompatibleWithInferredShape(resultType, accumulatedShape))
    return rewriter.notifyMatchFailure(
        op, llvm::Twine(opName) +
                " result type is incompatible with the broadcast shape");

  auto context = getContextArg(op, rewriter);
  if (mlir::failed(context))
    return mlir::failure();

  // A later pair can expose a folded shape conflict. Keep the complete chain
  // detached so a failed match cannot leave an earlier pair in the IR.
  mlir::Block pending;
  mlir::OpBuilder chainBuilder(rewriter.getContext());
  chainBuilder.setInsertionPointToEnd(&pending);
  mlir::Value accumulate = op->getOperand(0);
  for (unsigned i : llvm::seq<unsigned>(1, numInputs)) {
    mlir::Value rhs = op->getOperand(i);
    bool isFinal = i == numInputs - 1;
    mlir::RankedTensorType stepResultType =
        isFinal ? resultType
                : mlir::RankedTensorType::get(stepStaticShapes[i - 1],
                                              resultType.getElementType(),
                                              resultType.getEncoding());
    auto init = createBroadcastEmptyTensor(chainBuilder, loc, stepResultType,
                                           {accumulate, rhs});
    if (mlir::failed(init))
      return rewriter.notifyMatchFailure(
          op, llvm::Twine(opName) +
                  " result type is incompatible with the broadcast shape");

    accumulate = HipOpTy::create(chainBuilder, loc, stepResultType, *context,
                                 accumulate, rhs, *init)
                     ->getResult(0);
  }

  // Notify the rewriter only after all pairs succeed.
  while (!pending.empty()) {
    mlir::Operation *created = &pending.front();
    created->remove();
    rewriter.insert(created);
  }
  rewriter.replaceOp(op, accumulate);
  return mlir::success();
}

/// Build a hip.gqa op for the Whisper-MHA / Whisper-encoder-Attention paths.
///
/// Emits one `hip.gqa` op with the 19-slot AttrSizedOperandSegments layout
/// and replaces \p op's results positionally with the hip.gqa's results
/// (callers with fewer than 3 results — e.g. cross-attn or fused-QKV
/// Attention — simply drop the trailing present_* outputs on the floor).
///
/// Defined in HipGqaBuilder.cpp.  Shared between
/// MultiHeadAttentionConversion.cpp and AttentionConversion.cpp.
///
/// \param numHeads        N (== kv_num_heads; HPG=1, multi-head, not GQA)
/// \param scale           ONNX `scale` attr, or 0.0 sentinel for "auto-compute
///                        1/sqrt(head_size) at runtime"
/// \param noCausal        true for bidirectional (encoder / cross-attn);
///                        false for causal (decoder self-attn)
/// \param pastKey/pastValue  Past KV-cache buffers; nullptr when absent
///                        (encoder / cross-attn).  When null the corresponding
///                        operand_segment_size is 0.
/// \param seqlensK        1-D [B] i32 (must already be in scope; either a
///                        runtime arg or an arith.constant)
/// \param totalSeqLen     scalar i32 (must already be in scope)
/// \param outputType      hip.gqa output[0] type (== query type)
/// \param presentKeyType  hip.gqa present_key type (BNSH); for cross-attn or
///                        encoder paths an unused-but-required DPS init buffer
/// \param presentValueType ditto for present_value
/// \param attentionBias   Optional additive mask, [batch/1, heads/1, seq_q,
///                        seq_kv]. nullptr when absent.
/// \param presentLength   Optional index: the present buffers' sequence
///                        extent when it is dynamic and not the past's
///                        (present = concat(past, this step)).
mlir::LogicalResult buildHipGqaCall(
    mlir::Operation *op, mlir::PatternRewriter &rewriter, mlir::Value context,
    mlir::Value query, mlir::Value key, mlir::Value value, mlir::Value pastKey,
    mlir::Value pastValue, mlir::Value seqlensK, mlir::Value totalSeqLen,
    int64_t numHeads, float scale, bool noCausal,
    mlir::RankedTensorType outputType, mlir::RankedTensorType presentKeyType,
    mlir::RankedTensorType presentValueType,
    mlir::Value attentionBias = nullptr, mlir::Value presentLength = nullptr);

/// `readbackScalarToHost` recovering !hip.context from `op`. Falls back to a
/// bare `tensor.extract` when the function has no context arg (utility funcs /
/// pre-context-arg conversions) -- the only case where the unsynchronized load
/// is acceptable because there is no runtime to sync against.
inline mlir::Value
readbackScalarToHostOrExtract(mlir::PatternRewriter &rewriter,
                              mlir::Location loc, mlir::Operation *op,
                              mlir::Value rank0Tensor) {
  auto ctx = getContextArg(op, rewriter);
  if (mlir::failed(ctx))
    return mlir::tensor::ExtractOp::create(rewriter, loc, rank0Tensor,
                                           mlir::ValueRange{})
        .getResult();
  return readbackScalarToHost(rewriter, loc, *ctx, rank0Tensor);
}

/// `readbackShapeEntryToHost` recovering !hip.context from `op`. Falls back to
/// a bare `tensor.extract %shape[idx]` when there is no context arg.
inline mlir::Value
readbackShapeEntryToHostOrExtract(mlir::PatternRewriter &rewriter,
                                  mlir::Location loc, mlir::Operation *op,
                                  mlir::Value shape, int64_t idx) {
  auto ctx = getContextArg(op, rewriter);
  if (mlir::failed(ctx)) {
    mlir::Value cidx = mlir::arith::ConstantIndexOp::create(rewriter, loc, idx);
    return mlir::tensor::ExtractOp::create(rewriter, loc, shape,
                                           mlir::ValueRange{cidx})
        .getResult();
  }
  return readbackShapeEntryToHost(rewriter, loc, *ctx, shape, idx);
}

/// Element `index` of a small 1-D shape tensor, traced through its
/// construction (constants, from_elements, slices, constant-index gathers)
/// without reading device data. Returns an attribute for a compile-time
/// entry, the host scalar it was built from, or nullopt.
std::optional<OpFoldResult> findHostShapeEntry(Value shape, int64_t index);

// Pattern population functions (one per operator file)
void populateMatMulConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateEinsumConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateTransposeConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateElementwiseConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateSumConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populatePowerConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populatePowConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateActivationConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateBiasGeluConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateFastGeluConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateCastConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateReduceSumConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateReduceMeanConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateReduceL2ConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateMatMulNBitsConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateMatMulBnb4ConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateQMoEConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateQMoEAmdConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);
void populateGatherBlockQuantizedPreparePatterns(RewritePatternSet &patterns,
                                                 MLIRContext *ctx);
void populateGatherBlockQuantizedConversionPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *ctx);
void populateConvConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateNhwcConvConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateConvTransposeConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);
void populateNormConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateHyperConnectionConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);
void populateRotaryEmbeddingConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);
void populateOnnxRotaryEmbeddingConversionPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *ctx);
void populateGqaConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateMultiHeadAttentionConversionPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *ctx);
void populateAttentionConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateOnnxAttentionConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);
void populatePagedAttentionConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx);
void populateGatherConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateCompressConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateOneHotConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateGatherElementsConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx);
void populateTopKConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateRandomNormalLikeConversionPatterns(RewritePatternSet &patterns,
                                                MLIRContext *ctx);
void populateArgMaxConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateScatterElementsConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);
void populateShapeConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateReshapeConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);

/// Simplify host shape values after their ONNX producers are converted.
void simplifyReshapeShapeComputations(func::FuncOp funcOp);
void populateCausalConvWithStateConversionPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *ctx);
void populateNGramHashMappingConversionPatterns(RewritePatternSet &patterns,
                                                MLIRContext *ctx);
void populateGemmConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateWhereConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateLinearAttentionConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);
void populateGatedDeltaNetConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);
void populateDynamicSparseAttentionConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx);
void populateSparseAttentionIndexerConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx);
void populatePackedSparseAttentionIndexerConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx);
void populateSparsePagedAttentionConversionPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *ctx);
void populateRangeConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateEqualConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateDivConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateMinConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateMaxConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateReduceMaxConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateReduceMinConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateIsNaNConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateNotConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateBitwiseConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);
void populateCosConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateErfConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateSinConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateCeilConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateRoundConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateAtanConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateFloorConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateExpConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateLogConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateCumSumConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populatePadConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateTileConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateExpandConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateReduceProdConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateLessConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateGreaterConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);
void populateGreaterOrEqualConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx);
void populateLessOrEqualConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateGatherNDConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateSignConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateModConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateConstantOfShapeConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);
void populateSliceConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateScatterNDConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populateTensorScatterConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);
void populateIdentityConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateOrConversionPatterns(RewritePatternSet &patterns,
                                  MLIRContext *ctx);
void populateAndConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateXorConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateAbsConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateSizeConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateNonZeroConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);
void populateNonMaxSuppressionConversionPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *ctx);
void populateConcatConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateReluConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateImageScalerConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateLeakyReluConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);
void populatePReluConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateLRNConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateTriluConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateSwishConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);
void populateClipConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populatePoolConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);
void populateResizeConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
void populateQLinearConvConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateQLinearMatMulConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);
void populateUpsampleConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateGridSampleConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateRoiAlignConversionPatterns(RewritePatternSet &patterns,
                                        MLIRContext *ctx);
void populateGlobalPoolConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);
void populateFlattenConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);
void populateDepthToSpaceConversionPatterns(RewritePatternSet &patterns,
                                            MLIRContext *ctx);
void populateSpaceToDepthConversionPatterns(RewritePatternSet &patterns,
                                            MLIRContext *ctx);

void populateQdqConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);
void populateDynamicQuantizeLinearConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx);
void populateConvIntegerConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);
void populateMatMulIntegerConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx);

/// Canonicalize com.microsoft QuantizeLinear / DequantizeLinear represented as
/// onnx.Custom into native ONNX QDQ ops. Must run before QDQ conversion, which
/// only matches the native spelling.
void populateCustomQdqCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);

/// Pre-lowering pattern set: fold `Transpose(perm=[..,r,r-2])` into a
/// consuming `onnx.MatMul` as `hipdnn.transA` / `hipdnn.transB` so the
/// runtime can apply the swap inside hipBLASLt. Sibling of GatherShapeFold;
/// must run while ONNX ops are still present. See TransposeMatMulFold.cpp.
void populateTransposeMatMulFoldPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);

/// Pre-lowering pattern set: fold the f16->f32 Casts on skip/gamma and the
/// f32->f16 Cast on the output of an fp32 SkipSimplifiedLayerNormalization
/// into the norm itself (mixed-dtype hip.skip_rms_norm). See
/// SkipNormCastFold.cpp.
void populateSkipNormCastFoldPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);

/// Pre-lowering pattern set: collapse the Gather(Shape(x), const_idx)
/// idiom into tensor.from_elements over a tensor.dim of x. Must run
/// BEFORE lowerOnnxConstants so this ONNX-rooted matcher still sees the
/// generic onnx.Constant and its inline `value` attribute. The lowering creates
/// an inspectable hip.constant carrier; externalization happens later, after
/// compute conversion. See GatherShapeFold.cpp for the dynseqlen rationale.
void populateGatherShapeFoldPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);

/// Pre-lowering pattern set: rewrite the `Reshape(data, Shape(src))` idiom
/// so the shape operand becomes an explicit
/// `tensor.from_elements(tensor.dim(src, *))`. This lets ReshapeConversion's
/// `tensor.reshape` fallback recover per-output-dim sizes when the result has
/// >1 dynamic dim in one reassociation group (otherwise ReshapeConversion
/// ignores its second operand and emits the same SSA dim twice — the [N, N]
/// bug). Sibling of GatherShapeFold; must run while the producer is still a
/// generic ONNX op, before lowerOnnxConstants creates its carrier. See
/// ReshapeShapeFold.cpp.
void populateReshapeShapeFoldPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);

/// Pre-lowering pattern set: stamp `onnx.Pad`'s compile-time `pads` (and
/// optional `axes`) constant onto the op as `hipdnn.pad_amounts` /
/// `hipdnn.pad_axes` attributes so PadConversion can compute the dynamic
/// output shape from stable provenance attributes. Sibling of GatherShapeFold;
/// runs while generic ONNX constants are still available, before carrier
/// creation and the later standalone externalization. See PadShapeFold.cpp.
void populatePadShapeFoldPatterns(RewritePatternSet &patterns,
                                  MLIRContext *ctx);

/// Pre-lowering pattern set: stamp compile-time `onnx.Slice` starts/ends/axes/
/// steps onto the op as `hipdnn.slice_*` attributes so SliceDecompose can
/// rewrite to `tensor.extract_slice` after lowerOnnxConstants creates the
/// operand carriers. Sibling of PadShapeFold; it runs while the generic ONNX
/// constants are still directly matchable. See SliceShapeFold.cpp.
void populateSliceShapeFoldPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);

/// Pre-lowering pattern set: rewrite static high-rank onnx.Add/Sub/Mul/Div/
/// Less/Greater to collapse_shape -> rank-<=4 ONNX op -> expand_shape when
/// contiguous grouping preserves multidirectional broadcast semantics.
/// Unsafe or dynamic shapes stay at their original rank for compute conversion.
void populatePackBroadcastTo4DPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);

/// Pre-lowering pattern set: recover a sliding window from `onnx.Attention`'s
/// additive mask subgraph and stamp it as `hipdnn.local_window_size`, which
/// OnnxAttentionConversion then puts on `hip.gqa`. `onnx.Attention` has no
/// window attribute, so a windowed model expresses the window only in the mask
/// data and the runtime would otherwise score its whole key range. Must run
/// BEFORE `convertComputeOps`, which rewrites the mask's producers into
/// `hip.*` in an order this matcher cannot rely on. See
/// AttentionWindowFold.cpp.
void populateAttentionWindowFoldPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);

/// Pre-lowering pattern set: fold a sigmoid + correction-bias router built
/// outside a com.microsoft QMoE (TopK, GatherElements, ReduceSum and two
/// ScatterElements feeding router_probs / router_weights) into
/// `hip.qmoe {routing_type = "sigmoid_bias"}` over the fp32 logits. Must run
/// before `convertComputeOps` rewrites the chain. See QMoEConversion.cpp.
void populateQMoESigmoidRoutingFoldPatterns(RewritePatternSet &patterns,
                                            MLIRContext *ctx);

/// Returns the defining op of `v` when it is named `name`, or `nullptr`.
///   onnxProducer(%w, "onnx.Where") -> the onnx.Where that defines %w
inline Operation *onnxProducer(Value v, StringRef name) {
  Operation *op = v.getDefiningOp();
  return op && op->getName().getStringRef() == name ? op : nullptr;
}

/// Returns the value of a single-element integer onnx.Constant, or
/// std::nullopt when `v` has another producer.
inline std::optional<int64_t> scalarConstant(Value v) {
  Operation *op = onnxProducer(v, "onnx.Constant");
  auto attr = op ? op->getAttrOfType<DenseIntElementsAttr>("value") : nullptr;
  if (!attr || attr.getNumElements() != 1) {
    return std::nullopt;
  }
  return (*attr.getValues<APInt>().begin()).getSExtValue();
}

/// Returns true when `op` is a com.microsoft `SparseAttentionIndexer`
/// onnx.Custom with policy_mode = "qsa", the op IndexerRotaryFold and
/// IndexerCountsFold rewrite.
inline bool isQsaSparseAttentionIndexer(Operation *op) {
  auto fn = op->getAttrOfType<StringAttr>("function_name");
  auto domain = op->getAttrOfType<StringAttr>("domain_name");
  auto policy = op->getAttrOfType<StringAttr>("policy_mode");
  return op->getName().getStringRef() == "onnx.Custom" && fn &&
         fn.getValue() == "SparseAttentionIndexer" && domain &&
         domain.getValue() == "com.microsoft" && policy &&
         policy.getValue() == "qsa";
}

/// Per-frequency MRoPE section that IndexerRotaryFold stamps on a qsa
/// `SparseAttentionIndexer` after replacing cos_cache / sin_cache with the
/// base tables and appending rotary_position_ids at kRotaryPositionIdsIdx.
inline constexpr llvm::StringLiteral kRotarySectionsAttr =
    "hipdnn.rotary_sections";
inline constexpr size_t kRotaryPositionIdsIdx = 14;
/// The kernels store the rotary section map as bytes.
inline constexpr int64_t kMaxRotarySections = 256;

/// Pre-lowering pattern set: fold the Gather/Where/Concat subgraph that builds
/// a qsa `SparseAttentionIndexer`'s MRoPE cos/sin tables into
/// the indexer, which then gathers only the rows it rotates instead of reading
/// tables sized by the bound rotary history. Must run BEFORE
/// `lowerOnnxConstants` (it reads the section masks and section indices) and
/// `convertComputeOps`. See IndexerRotaryFold.cpp.
void populateIndexerRotaryFoldPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);

/// Marker IndexerCountsFold stamps on a qsa `SparseAttentionIndexer` it gave
/// a third result: the i32 [B, S] count of valid selected_indices per row.
inline constexpr llvm::StringLiteral kSelectedCountsAttr =
    "hipdnn.selected_counts";

/// Pre-lowering pattern set: replace the
/// `ReduceSum(Where(GreaterOrEqual(selected_indices, 0), 1, 0))` glue that
/// counts a qsa `SparseAttentionIndexer`'s valid entries per row with a counts
/// result of the indexer. Must run BEFORE `lowerOnnxConstants` (it reads the
/// glue's constants) and `convertComputeOps`. See IndexerCountsFold.cpp.
void populateIndexerCountsFoldPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);

/// Pre-lowering pattern set: rewrite a ScatterND of flattened features over
/// the elements of a mask repeated along the last dim into a ScatterND of
/// whole feature rows. Must run BEFORE `populateGatherShapeFoldPatterns`
/// replaces the `Gather(Shape(indices), 0)` it matches. See
/// MaskedRowScatterFold.cpp.
void populateMaskedRowScatterFoldPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);

/// Input slots the pre-lowering folds append to a com.microsoft
/// `DynamicSparseAttention` after its 17 ORT inputs (absent ones are None):
/// the gate, then q_norm_weight, k_norm_weight, position_ids, cos_cache and
/// sin_cache of a folded q/k norm + MRoPE prologue (DsaPrologueFold, which
/// also stamps the epsilon, section and layout attributes below), then the
/// past_sequence_length of the indexer QsaPairFold paired it with.
inline constexpr size_t kDsaGateIdx = 17;
inline constexpr size_t kDsaPrologueIdx = 18;
inline constexpr size_t kDsaPrologueInputs = 5;
inline constexpr size_t kDsaPastSequenceLengthIdx =
    kDsaPrologueIdx + kDsaPrologueInputs;
inline constexpr size_t kDsaMaxInputs = kDsaPastSequenceLengthIdx + 1;
inline constexpr llvm::StringLiteral kDsaNormEpsilonAttr =
    "hipdnn.dsa_norm_epsilon";
inline constexpr llvm::StringLiteral kDsaMropeSectionAttr =
    "hipdnn.dsa_mrope_section";
inline constexpr llvm::StringLiteral kDsaMropeLayoutAttr =
    "hipdnn.dsa_mrope_layout";

/// Pre-lowering pattern set: fold the work around a com.microsoft
/// `DynamicSparseAttention` into it: a `Mul(output, Sigmoid(g))` gate, the
/// per-head SimplifiedLayerNormalization + MRotaryEmbedding of query and key,
/// and the `Split` of a packed QKV projection. Must run BEFORE
/// `lowerOnnxConstants` (it reads Reshape shapes) and `convertComputeOps`.
/// See DsaPrologueFold.cpp.
void populateDsaPrologueFoldPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx);

/// Marker QsaPairFold stamps on a qsa `SparseAttentionIndexer` whose
/// selection only paired `DynamicSparseAttention` ops read.
inline constexpr llvm::StringLiteral kQsaPairAttr = "hipdnn.qsa_pair";

/// Pre-lowering pattern set: pair a qsa `SparseAttentionIndexer` with the
/// `DynamicSparseAttention` ops that consume its selection and counts, so the
/// indexer skips the rows that select every position and the attention takes
/// those rows' positions in order. Must run after IndexerCountsFold has given
/// the indexer its counts result and BEFORE `convertComputeOps`. See
/// QsaPairFold.cpp.
void populateQsaPairFoldPatterns(RewritePatternSet &patterns, MLIRContext *ctx);

/// Pre-lowering pattern set: collapse ORT's inlined `FastGelu` primitive
/// chain (Pow / Mul / Sum / Tanh) back into a single
/// `onnx.Gelu(approximate="tanh")`. ORT inlines the Gelu function body
/// for some loading paths (notably dynamic-shape models) and the inlined
/// primitives have no MorphiZen converters. Must run BEFORE
/// `lowerOnnxConstants` so the ONNX-rooted matcher sees generic constant
/// producers and their literal values (3.0, 0.044715, sqrt(2/π), 1.0, 0.5).
/// See FastGeluFusion.cpp.
void populateFastGeluFusionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.Pow(x, c)` (constant scalar
/// exponent c, optionally wrapped in `onnx.Cast`/`onnx.CastLike`) into ONNX
/// primitives (`onnx.Mul` / `onnx.Sqrt` / `onnx.Reciprocal`), which then flow
/// through their own ONNX→HIP converters in `convertComputeOps`. It runs before
/// `lowerOnnxConstants` because the matcher follows generic ONNX Constant/Cast
/// chains. Carrier values remain inspectable; the standalone externalizer runs
/// only after compute conversion. See PowerConversion.cpp.
void populatePowDecompositionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx);
/// Pre-lowering pattern set: collapse the inlined erf-form `Gelu` primitive
/// chain (Div / Erf / Sum / Mul, optionally wrapped in CastLike scalars and
/// `Sqrt(2.0)`) back into a single `onnx.Gelu(approximate="none")`. Some
/// exports (e.g. ConvNeXt) inline the exact erf-based Gelu definition
/// `0.5 * x * (1 + erf(x / sqrt(2)))` as primitives that have no MorphiZen
/// converters. Must run BEFORE `lowerOnnxConstants` so the ONNX-rooted matcher
/// sees the generic wrapped constants and their literal values (1.0, 2.0,
/// 0.5).
/// See ErfGeluFusion.cpp.
void populateErfGeluFusionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx);

/// Pre-lowering pattern set: fuse Reshape(x, [0, G, -1]) ->
/// InstanceNormalization(1, 0) -> Reshape(_, Shape(x)) -> [Mul gamma] ->
/// [Add beta] -> [x * Sigmoid(x)] into com.microsoft GroupNorm (NCHW).
/// See GroupNormDecompositionFusion.cpp.
void populateGroupNormDecompositionFusionPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *ctx);

/// Pre-lowering pattern set: decompose vision/projector ops that have no
/// direct MorphiZen converter into supported primitives —
/// AveragePool(kernel==stride) → Reshape/Transpose/ReduceMean, Pow(x, c) →
/// repeated Mul, ReduceMean → ReduceSum·(1/N), and broadcasting Div →
/// Mul(x, Reciprocal). Emits
/// `onnx.*` ops with result types built explicitly from the dims the
/// rewriter already knows (no separate shape pass needed at emission;
/// `--hip-infer-shapes` resolves any residual dynamic dims post-conversion).
/// Runs in the same ExistingOps pre-lowering set as FastGeluFusion. See
/// ProjectorOpsRewrites.cpp.
void populateProjectorOpsRewritePatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.HardSigmoid` into
/// `onnx.Mul` / `onnx.Add` / `onnx.Clip`, which then flow through their own
/// ONNX→HIP converters in `convertComputeOps`. Lives in the pre-lowering loop
/// for the same reason as PowDecompose: the emitted onnx.* primitives are only
/// picked up because that loop runs to a fixed point. See
/// HardSigmoidConversion.cpp.
void populateHardSigmoidConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx);

/// onnx.LogSoftmax over the last axis -> ReduceMax / Sub / Exp / ReduceSum /
/// Log / Sub, the form that keeps every intermediate in range. Pre-lowering,
/// for the same reason as PowDecompose. See LogSoftmaxConversion.cpp.
void populateLogSoftmaxConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.HardSwish` into
/// `x * onnx.HardSigmoid(x, alpha=1/6, beta=0.5)`. The inner HardSigmoid is
/// picked up by populateHardSigmoidConversionPatterns in the same loop. See
/// HardSwishConversion.cpp.
void populateHardSwishConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.LpNormalization` into a small
/// chain of already-supported ONNX primitives (Mul / Sqrt / ReduceSum /
/// Div). Lives in the pre-lowering loop next to FastGeluFusion /
/// ProjectorOpsRewrites so the freshly-emitted onnx.* primitives become
/// "existing" ops by the next round and reach `convertComputeOps`'s
/// converters as ordinary onnx.* ops. See LpNormalizationConversion.cpp.
void populateLpNormalizationConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.ReduceSumSquare` into
/// onnx.Mul + onnx.ReduceSum, its ONNX function body. Lives in the
/// pre-lowering loop for the same reason as LpNormalization. See
/// ReduceSumSquareConversion.cpp.
void populateReduceSumSquareConversionPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx);

/// Pre-lowering pattern set: decompose `onnx.ReduceL1` (ReduceSum of Abs),
/// `onnx.ReduceLogSum` (Log of ReduceSum) and `onnx.ReduceLogSumExp` (with the
/// maximum subtracted first). See ReduceL1LogSumConversion.cpp.
void populateReduceL1LogSumConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx);
/// Pre-lowering pattern set: unroll `onnx.LSTM` over its static sequence
/// length into onnx.Gemm, onnx.Sigmoid, onnx.Tanh, onnx.Mul and onnx.Add,
/// joined by Split / Unsqueeze / Concat views. Lives in the pre-lowering loop
/// for the same reason as HardSigmoid. See LstmConversion.cpp.
void populateLstmDecompositionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx);

} // namespace hip
} // namespace mlir

#endif // HIP_CONVERSION_ONNXTOHIP_UTILS_H
