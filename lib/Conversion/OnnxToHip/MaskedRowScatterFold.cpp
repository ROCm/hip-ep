/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- MaskedRowScatterFold.cpp - Scatter masked rows as rows -------------===//
//
// Multimodal embedding graphs write the image features over the placeholder
// tokens one element at a time:
//
//   m       = Expand(Unsqueeze(mask, -1), Shape(data))        [B, S, H]
//   indices = Transpose(NonZero(m))                           [N, 3]
//   updates = Slice(Reshape(features, [-1]), 0, N)            [N]
//   out     = ScatterND(data, indices, updates)               [B, S, H]
//
// - NonZero reserves 3 * B * S * H i64 coordinates, even for an empty mask.
// - m is constant along H and NonZero is row-major, so the H coordinates of
//   the r-th selected row are consecutive and take features row r.
// - The fold therefore scatters rows, which needs 2 * B * S coordinates:
//
//   indices = Transpose(NonZero(Expand(mask, [B, S])))        [R, 2]
//   updates = Slice(features, 0, R)                           [R, H]
//
// - The Expand to [B, S] keeps the broadcast of a mask with fewer rows than
//   data.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SetVector.h"

#include <optional>

namespace mlir {
namespace hip {
namespace {

/// Returns the value of a single-element integer onnx.Constant, or
/// std::nullopt when `v` has another producer.
std::optional<int64_t> scalarConstant(Value v) {
  Operation *op = onnxProducer(v, "onnx.Constant");
  auto attr = op ? op->getAttrOfType<DenseIntElementsAttr>("value") : nullptr;
  if (!attr || attr.getNumElements() != 1) {
    return std::nullopt;
  }
  return (*attr.getValues<APInt>().begin()).getSExtValue();
}

int64_t rankOf(Value v) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  return type ? type.getRank() : -1;
}

/// Returns true when `v` is the onnx.Shape of `source` over all of its dims.
bool isFullShapeOf(Value v, Value source) {
  Operation *shape = onnxProducer(v, "onnx.Shape");
  auto type = dyn_cast<RankedTensorType>(v.getType());
  return shape && shape->getOperand(0) == source && type &&
         type.getRank() == 1 && type.getDimSize(0) == rankOf(source);
}

/// Returns true when `v` is the one-element tensor Shape(source)[0].
bool isLeadingDimOf(Value v, Value source) {
  if (Operation *unsqueeze = onnxProducer(v, "onnx.Unsqueeze")) {
    v = unsqueeze->getOperand(0);
  }
  Operation *gather = onnxProducer(v, "onnx.Gather");
  return gather && isFullShapeOf(gather->getOperand(0), source) &&
         scalarConstant(gather->getOperand(1)) == 0;
}

/// Returns the rank 2 mask that `v` repeats along the last dim of `data`, or a
/// null Value. Exporters may emit the same Expand more than once:
///   Expand(Expand(Unsqueeze(mask, -1), Shape(data)), Shape(data)) -> mask
Value matchRowMask(Value v, Value data) {
  Operation *expand = onnxProducer(v, "onnx.Expand");
  if (!expand) {
    return {};
  }
  for (; expand; expand = onnxProducer(v, "onnx.Expand")) {
    if (!isFullShapeOf(expand->getOperand(1), data)) {
      return {};
    }
    v = expand->getOperand(0);
  }
  Operation *unsqueeze = onnxProducer(v, "onnx.Unsqueeze");
  if (!unsqueeze || unsqueeze->getNumOperands() != 2 ||
      rankOf(unsqueeze->getOperand(0)) != 2) {
    return {};
  }
  std::optional<int64_t> axis = scalarConstant(unsqueeze->getOperand(1));
  return axis == -1 || axis == 2 ? unsqueeze->getOperand(0) : Value();
}

/// Returns the tensor with a static last dim of `hidden` that `flat` is a
/// rank 1 onnx.Reshape of, or a null Value. Looks through nested Reshapes,
/// whose own result types may have lost that dim.
Value matchFlattenedRows(Value flat, int64_t hidden) {
  if (rankOf(flat) != 1) {
    return {};
  }
  while (Operation *reshape = onnxProducer(flat, "onnx.Reshape")) {
    flat = reshape->getOperand(0);
    auto type = dyn_cast<RankedTensorType>(flat.getType());
    if (type && type.getRank() >= 2 && type.getShape().back() == hidden) {
      return flat;
    }
  }
  return {};
}

/// Erases the onnx ops that feed only `roots` once those have no uses. The
/// constants stay for lowerOnnxConstants, which owns them.
void eraseDeadProducers(PatternRewriter &rewriter,
                        ArrayRef<Operation *> roots) {
  llvm::SetVector<Operation *> worklist(roots.begin(), roots.end());
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    StringRef name = op->getName().getStringRef();
    if (!op->use_empty() || !name.starts_with("onnx.") ||
        name == "onnx.Constant") {
      continue;
    }
    for (Value operand : op->getOperands()) {
      if (Operation *def = operand.getDefiningOp()) {
        worklist.insert(def);
      }
    }
    rewriter.eraseOp(op);
  }
}

struct MaskedRowScatterFold : public RewritePattern {
  MaskedRowScatterFold(MLIRContext *ctx)
      : RewritePattern("onnx.ScatterND", /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *scatter,
                                PatternRewriter &rewriter) const override {
    Value data = scatter->getOperand(0);
    Value indices = scatter->getOperand(1);
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto reduction = scatter->getAttrOfType<StringAttr>("reduction");
    if (!dataType || dataType.getRank() != 3 || dataType.isDynamicDim(2) ||
        (reduction && reduction.getValue() != "none")) {
      return rewriter.notifyMatchFailure(
          scatter, "not a plain scatter into [B, S, static H]");
    }
    int64_t hidden = dataType.getDimSize(2);

    Operation *transpose = onnxProducer(indices, "onnx.Transpose");
    auto perm =
        transpose ? transpose->getAttrOfType<ArrayAttr>("perm") : ArrayAttr();
    Operation *nonZero =
        perm && perm == rewriter.getI64ArrayAttr({1, 0})
            ? onnxProducer(transpose->getOperand(0), "onnx.NonZero")
            : nullptr;
    Value mask = nonZero ? matchRowMask(nonZero->getOperand(0), data) : Value();
    if (!mask) {
      return rewriter.notifyMatchFailure(
          scatter, "indices do not come from a mask repeated along H");
    }
    if (!nonZero->hasOneUse() ||
        llvm::any_of(transpose->getUsers(), [&](Operation *user) {
          return user != scatter &&
                 user->getName().getStringRef() != "onnx.Shape";
        })) {
      return rewriter.notifyMatchFailure(
          scatter, "element coordinates have another reader");
    }

    Operation *slice = onnxProducer(scatter->getOperand(2), "onnx.Slice");
    if (!slice || slice->getNumOperands() < 3 ||
        scalarConstant(slice->getOperand(1)) != 0 ||
        !isLeadingDimOf(slice->getOperand(2), indices) ||
        (slice->getNumOperands() == 5 &&
         !onnxProducer(slice->getOperand(4), "onnx.NoValue") &&
         scalarConstant(slice->getOperand(4)) != 1)) {
      return rewriter.notifyMatchFailure(
          scatter, "updates are not the first N flattened features");
    }
    Value features = matchFlattenedRows(slice->getOperand(0), hidden);
    if (!features) {
      return rewriter.notifyMatchFailure(scatter,
                                         "features are not rows of H elements");
    }

    Location loc = scatter->getLoc();
    Type i64 = rewriter.getI64Type();
    constexpr int64_t kDynamic = ShapedType::kDynamic;
    auto createOnnx = [&](StringRef name, ValueRange operands, Type type,
                          ArrayRef<NamedAttribute> attrs = {}) -> Value {
      OperationState state(loc, name, operands, type, attrs);
      return rewriter.create(state)->getResult(0);
    };
    auto dimAs = [&](Value v, int64_t dim, Type type) -> Value {
      Value size = rewriter.createOrFold<tensor::DimOp>(loc, v, dim);
      return arith::IndexCastOp::create(rewriter, loc, type, size);
    };

    Value rowShape = tensor::FromElementsOp::create(
        rewriter, loc, ValueRange{dimAs(data, 0, i64), dimAs(data, 1, i64)});
    Value rowMask =
        createOnnx("onnx.Expand", {mask, rowShape},
                   RankedTensorType::get(
                       dataType.getShape().take_front(2),
                       cast<ShapedType>(mask.getType()).getElementType()));
    Value coordinates = createOnnx("onnx.NonZero", rowMask,
                                   RankedTensorType::get({2, kDynamic}, i64));
    Value rowIndices = createOnnx("onnx.Transpose", coordinates,
                                  RankedTensorType::get({kDynamic, 2}, i64),
                                  rewriter.getNamedAttr("perm", perm));

    auto rowsType =
        RankedTensorType::get({kDynamic, hidden}, dataType.getElementType());
    if (rankOf(features) != 2) {
      auto shapeType = RankedTensorType::get({2}, i64);
      Value shape = createOnnx(
          "onnx.Constant", {}, shapeType,
          rewriter.getNamedAttr(
              "value", DenseElementsAttr::get(shapeType,
                                              ArrayRef<int64_t>{-1, hidden})));
      features = createOnnx("onnx.Reshape", {features, shape}, rowsType);
    }
    Value starts = slice->getOperand(1);
    Type boundType = cast<ShapedType>(starts.getType()).getElementType();
    Value rowCount = tensor::FromElementsOp::create(
        rewriter, loc, ValueRange{dimAs(rowIndices, 0, boundType)});
    // `starts` is [0], which is also the axis to slice.
    Value updates = createOnnx("onnx.Slice",
                               {features, starts, rowCount, starts}, rowsType);

    Value result =
        createOnnx("onnx.ScatterND", {data, rowIndices, updates},
                   scatter->getResult(0).getType(), scatter->getAttrs());
    rewriter.replaceOp(scatter, result);
    eraseDeadProducers(rewriter, {transpose, slice});
    return success();
  }
};

} // namespace

void populateMaskedRowScatterFoldPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<MaskedRowScatterFold>(ctx);
}

} // namespace hip
} // namespace mlir
