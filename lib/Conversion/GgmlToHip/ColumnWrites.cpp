/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ColumnWrites.cpp - Concatenated rows written in place -------------===//
//
// A concatenation of row parts along the rows' width (a latent query: each
// head's latent product, then its rotated part) is a copy of each part into
// the concatenated rows. Here the producers that can write a column window
// of wider rows write their parts into the concatenated rows themselves:
//
//   - hip.kquant_mul_mat_id_q8_1 (output_offset): each of its rows a part;
//   - hip.head_norm_rope (head_width, output_offset): each head of its rows
//     a part, a concatenated row a head.
//
// The producers write one after another into one tensor, each the result of
// the one before its destination; no part is copied.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// The value `value` is a reshape of, through reshapes no one else reads
/// but shape queries.
Value exclusiveSource(Value value, Operation *reader) {
  while (true) {
    for (Operation *user : value.getUsers())
      if (user != reader && !isa<tensor::DimOp>(user))
        return Value();
    Operation *op = value.getDefiningOp();
    if (!op || !isa<tensor::ReshapeOp, tensor::CollapseShapeOp,
                    tensor::ExpandShapeOp, tensor::CastOp>(op))
      return value;
    reader = op;
    value = op->getOperand(0);
  }
}

/// A part of the concatenated rows and what makes it: the producer's output
/// as wider rows, and how it writes into them.
struct Part {
  Operation *producer = nullptr;
  int64_t offset = 0;
  int64_t width = 0;
};

/// Whether `producer`'s result, `width` values a row (each row's part, or a
/// head's), can be written into a column window of wider rows.
bool writesColumns(Operation *producer, int64_t width) {
  if (auto product = dyn_cast<KQuantMulMatIdQ8_1Op>(producer))
    return product.hasPureTensorSemantics() && !product.getQuantizedOutput() &&
           product.getOutputOffset() == 0 &&
           static_cast<int64_t>(product.getN()) == width &&
           cast<RankedTensorType>(product.getOutput().getType())
                   .getShape()
                   .back() == width;
  if (auto head = dyn_cast<HeadNormRopeOp>(producer)) {
    auto type = cast<RankedTensorType>(head.getOutput().getType());
    return head.hasPureTensorSemantics() && head.getCos() &&
           head.getHeadWidth() == 0 && head.getOutputOffset() == 0 &&
           static_cast<int64_t>(head.getRopeHeads()) > 0 &&
           type.getDimSize(1) ==
               static_cast<int64_t>(head.getRopeHeads()) * width;
  }
  return false;
}

/// The producer's output type with its rows `rowWidth` wide: a product's
/// rows, or a row of `heads` concatenated rows for a head preparation.
RankedTensorType widened(Operation *producer, int64_t rowWidth) {
  if (auto head = dyn_cast<HeadNormRopeOp>(producer)) {
    auto type = cast<RankedTensorType>(head.getOutput().getType());
    return RankedTensorType::get(
        {type.getDimSize(0),
         static_cast<int64_t>(head.getRopeHeads()) * rowWidth},
        type.getElementType());
  }
  auto type = cast<RankedTensorType>(producer->getResult(0).getType());
  SmallVector<int64_t> shape(type.getShape());
  shape.back() = rowWidth;
  return RankedTensorType::get(shape, type.getElementType());
}

/// The producer again, writing its part into `destination` (wider rows) from
/// column `offset`; its result.
Value writeInto(PatternRewriter &rewriter, Operation *producer,
                Value destination, int64_t offset, int64_t width) {
  Operation *copy = rewriter.clone(*producer);
  copy->getResult(0).setType(destination.getType());
  if (auto product = dyn_cast<KQuantMulMatIdQ8_1Op>(copy)) {
    product.getOutputMutable().assign(destination);
    product.setOutputOffset(offset);
  } else {
    auto head = cast<HeadNormRopeOp>(copy);
    head.getOutputMutable().assign(destination);
    head.setHeadWidth(width);
    head.setOutputOffset(offset);
  }
  return copy->getResult(0);
}

struct WriteConcatenatedRows final : OpRewritePattern<tensor::ConcatOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ConcatOp concat,
                                PatternRewriter &rewriter) const override {
    auto type = cast<RankedTensorType>(concat.getType());
    const int64_t rank = type.getRank();
    if (static_cast<int64_t>(concat.getDim()) != rank - 1 ||
        type.isDynamicDim(rank - 1) || !type.getElementType().isF32() ||
        type.getNumDynamicDims() > 1)
      return rewriter.notifyMatchFailure(concat, "not a concat of row parts");
    // Each part from a producer that writes column windows, the part's rows
    // (reshapes keep their order) its rows or heads.
    SmallVector<Part> parts;
    int64_t offset = 0;
    for (Value input : concat.getInputs()) {
      const int64_t width =
          cast<RankedTensorType>(input.getType()).getShape().back();
      Value source = exclusiveSource(input, concat);
      Operation *producer = source ? source.getDefiningOp() : nullptr;
      if (!producer || producer->getNumResults() != 1 ||
          !writesColumns(producer, width) ||
          llvm::any_of(parts,
                       [&](const Part &p) { return p.producer == producer; }))
        return rewriter.notifyMatchFailure(concat, "a part no producer writes");
      parts.push_back({producer, offset, width});
      offset += width;
    }
    Block *block = concat->getBlock();
    if (llvm::any_of(parts, [&](const Part &p) {
          return p.producer->getBlock() != block;
        }))
      return rewriter.notifyMatchFailure(concat, "producers elsewhere");
    llvm::sort(parts, [](const Part &a, const Part &b) {
      return a.producer->isBeforeInBlock(b.producer);
    });

    // The concatenated rows, empty, before the first producer: as many as
    // the first producer's rows of its part.
    const Part &first = parts.front();
    rewriter.setInsertionPoint(first.producer);
    Location loc = concat.getLoc();
    Value destination;
    {
      Value init = cast<DestinationStyleOpInterface>(first.producer)
                       .getDpsInits()
                       .front();
      SmallVector<Value> dynamic;
      if (type.getNumDynamicDims() == 1) {
        // The concat's elements: the first part's rows times their width.
        Value rows = arith::DivUIOp::create(
            rewriter, loc, elementCount(rewriter, loc, init),
            arith::ConstantIndexOp::create(rewriter, loc, first.width));
        dynamic.push_back(arith::DivUIOp::create(
            rewriter, loc,
            arith::MulIOp::create(rewriter, loc, rows,
                                  arith::ConstantIndexOp::create(
                                      rewriter, loc, type.getShape().back())),
            arith::ConstantIndexOp::create(rewriter, loc,
                                           staticProduct(type))));
      }
      destination = tensor::EmptyOp::create(rewriter, loc, type, dynamic);
    }
    for (const Part &part : parts) {
      rewriter.setInsertionPoint(part.producer);
      Location at = part.producer->getLoc();
      Value rows =
          reshapeElementsTo(rewriter, at, destination,
                            widened(part.producer, type.getShape().back()));
      Value written =
          writeInto(rewriter, part.producer, rows, part.offset, part.width);
      destination = reshapeElementsTo(rewriter, at, written, type);
    }
    rewriter.replaceOp(concat, destination);
    return success();
  }
};

} // namespace

void populateHipColumnWritePatterns(RewritePatternSet &patterns) {
  patterns.add<WriteConcatenatedRows>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
