/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/IR/HipConstantData.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/APFloat.h>

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDCONSTANTELEMENTWISEPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

/// Folded results are new inline attributes, owned by the context for its
/// lifetime and copied again when externalized.
constexpr int64_t kMaxFoldedBytes = int64_t{16} << 20;

bool isFoldableFloat(Type type) {
  return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
}

/// The bytes of a memory-address carrier, which readConstantData never reads.
FailureOr<DenseElementsAttr> readMemoryConstant(ConstantOp constant,
                                                RankedTensorType type) {
  const int64_t size = constant.getSizeAttr().getInt();
  const int64_t elementBytes = (type.getElementTypeBitWidth() + 7) / 8;
  const int64_t address = constant.getMemoryAddressAttr().getInt();
  if (address == 0 || size != type.getNumElements() * elementBytes)
    return failure();
  ArrayRef<char> raw(reinterpret_cast<const char *>(address),
                     static_cast<size_t>(size));
  if (!DenseElementsAttr::isValidRawBuffer(type, raw))
    return failure();
  return DenseElementsAttr::getFromRawBuffer(type, raw);
}

/// The values of a readable constant operand of a static float type.
std::optional<SmallVector<double>> readValues(Value value,
                                              bool readMemoryConstants) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape())
    return std::nullopt;
  FailureOr<DenseElementsAttr> data = failure();
  if (constant.getSourceKind() != ConstantOp::SourceKind::Memory)
    data = readConstantData(constant, type);
  else if (readMemoryConstants)
    data = readMemoryConstant(constant, type);
  if (failed(data))
    return std::nullopt;
  SmallVector<double> values;
  values.reserve(type.getNumElements());
  for (const APFloat &v : data->getValues<APFloat>())
    values.push_back(v.convertToDouble());
  return values;
}

/// Per-dimension element strides of `operand` read at the coordinates of
/// `result`, numpy-style: the operand is right-aligned, and a dimension it
/// lacks or has as 1 does not advance. Fails if the shapes do not broadcast.
std::optional<SmallVector<int64_t>> broadcastStrides(RankedTensorType operand,
                                                     RankedTensorType result) {
  const int64_t rank = result.getRank();
  const int64_t lead = rank - operand.getRank();
  if (lead < 0)
    return std::nullopt;
  SmallVector<int64_t> strides(rank, 0);
  int64_t stride = 1;
  for (int64_t d = operand.getRank() - 1; d >= 0; --d) {
    const int64_t size = operand.getDimSize(d);
    if (size == result.getDimSize(lead + d))
      strides[lead + d] = size == 1 ? 0 : stride;
    else if (size != 1)
      return std::nullopt;
    stride *= size;
  }
  return strides;
}

/// `type` filled with `values`, rounded to nearest-even in its element type.
DenseElementsAttr buildFloatAttr(RankedTensorType type,
                                 ArrayRef<double> values) {
  Type elementType = type.getElementType();
  if (elementType.isF64())
    return DenseElementsAttr::get(type, values);
  const llvm::fltSemantics &semantics =
      cast<FloatType>(elementType).getFloatSemantics();
  SmallVector<APFloat> rounded;
  rounded.reserve(values.size());
  for (double v : values) {
    APFloat f(v);
    bool losesInfo = false;
    f.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    rounded.push_back(f);
  }
  return DenseElementsAttr::get(type, rounded);
}

template <typename OpT>
struct FoldConstantBinary : public OpRewritePattern<OpT> {
  using Fn = double (*)(double, double);

  FoldConstantBinary(MLIRContext *context, Fn fn, bool readMemoryConstants)
      : OpRewritePattern<OpT>(context), fn(fn),
        readMemoryConstants(readMemoryConstants) {}

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected tensor mode");
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType || !resultType.hasStaticShape() ||
        !isFoldableFloat(resultType.getElementType()))
      return rewriter.notifyMatchFailure(op, "expected a static float result");
    const int64_t elementBytes = resultType.getElementTypeBitWidth() / 8;
    if (resultType.getNumElements() * elementBytes > kMaxFoldedBytes)
      return rewriter.notifyMatchFailure(op, "result too large to inline");

    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType ||
        lhsType.getElementType() != resultType.getElementType() ||
        rhsType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(op, "mixed element types");
    std::optional<SmallVector<int64_t>> lhsStrides =
        broadcastStrides(lhsType, resultType);
    std::optional<SmallVector<int64_t>> rhsStrides =
        broadcastStrides(rhsType, resultType);
    if (!lhsStrides || !rhsStrides)
      return rewriter.notifyMatchFailure(op, "operands do not broadcast");

    std::optional<SmallVector<double>> lhs =
        readValues(op.getLhs(), readMemoryConstants);
    if (!lhs)
      return rewriter.notifyMatchFailure(op, "lhs is not a readable constant");
    std::optional<SmallVector<double>> rhs =
        readValues(op.getRhs(), readMemoryConstants);
    if (!rhs)
      return rewriter.notifyMatchFailure(op, "rhs is not a readable constant");

    // Walk the result in row-major order, carrying each operand's offset.
    const int64_t rank = resultType.getRank();
    SmallVector<int64_t> index(rank, 0);
    int64_t l = 0, r = 0;
    SmallVector<double> values(resultType.getNumElements());
    for (double &v : values) {
      v = fn((*lhs)[l], (*rhs)[r]);
      for (int64_t d = rank - 1; d >= 0; --d) {
        l += (*lhsStrides)[d];
        r += (*rhsStrides)[d];
        if (++index[d] < resultType.getDimSize(d))
          break;
        l -= (*lhsStrides)[d] * index[d];
        r -= (*rhsStrides)[d] * index[d];
        index[d] = 0;
      }
    }

    rewriter.replaceOpWithNewOp<ConstantOp>(op, resultType,
                                            buildFloatAttr(resultType, values));
    return success();
  }

private:
  Fn fn;
  bool readMemoryConstants;
};

struct FoldConstantElementwisePass
    : public impl::FoldConstantElementwisePassBase<
          FoldConstantElementwisePass> {
  using FoldConstantElementwisePassBase::FoldConstantElementwisePassBase;

  explicit FoldConstantElementwisePass(bool readMemoryConstants)
      : readMemoryConstants(readMemoryConstants) {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<FoldConstantBinary<AddOp>>(
        context, +[](double a, double b) { return a + b; },
        readMemoryConstants);
    patterns.add<FoldConstantBinary<SubOp>>(
        context, +[](double a, double b) { return a - b; },
        readMemoryConstants);
    patterns.add<FoldConstantBinary<MulOp>>(
        context, +[](double a, double b) { return a * b; },
        readMemoryConstants);
    patterns.add<FoldConstantBinary<DivOp>>(
        context, +[](double a, double b) { return a / b; },
        readMemoryConstants);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }

  bool readMemoryConstants = false;
};

} // namespace

std::unique_ptr<mlir::Pass>
createFoldConstantElementwisePass(bool readMemoryConstants) {
  return std::make_unique<FoldConstantElementwisePass>(readMemoryConstants);
}

} // namespace mlir::hip
