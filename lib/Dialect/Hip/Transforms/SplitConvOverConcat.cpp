/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- SplitConvOverConcat.cpp - conv(concat(a, b)) as conv(a) + conv(b) --===//
//
// A convolution is linear in its input channels, so a conv that reads the
// channel concat of two tensors is the sum of two convs, one per tensor, each
// with its slice of the filter:
//
//   conv(concat(a, b), W, bias) = conv(a, W[:, :Ca]) + conv(b, W[:, Ca:], bias)
//
// Before:
//   %c = concat of %a and %b on the channel axis (hip.concat, or the
//        tensor.insert_slice chain into tensor.empty the importer writes)
//   %y = hip.conv(%ctx) ins(%c, %w, %bias : ...) outs(%e : ...)
// After:
//   %t  = hip.conv(%ctx) ins(%a, %wa : ...) outs(%e0 : ...)
//   %y0 = hip.conv(%ctx) ins(%b, %wb, %bias : ...) outs(%e : ...)
//   %y  = hip.add(%ctx) ins(%y0, %t : ...) outs(%e1 : ...)
//
// The concat tensor is never stored: each conv reads its own producer, and
// the add (with the activation that follows) fuses into the second conv's
// kernel as a residual. The partial result %t is rounded to the element type
// once more than in the single conv.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "RocMlirFusionPredicates.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstring>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_SPLITCONVOVERCONCATPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// A channel concat of two static rank-4 tensors, read by one op.
struct ChannelConcat {
  Value first, second; // channels [0, C0) and [C0, C0 + C1) of the concat
  // The ops that build the concat, reader first.
  SmallVector<Operation *, 3> ops;
};

bool isStaticRank4(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.getRank() == 4 && tensor.hasStaticShape();
}

// Whether `piece` covers channels [offset, offset + C) of `whole` and all of
// its other axes.
bool isChannelPiece(Value piece, RankedTensorType whole, int64_t offset) {
  auto type = dyn_cast<RankedTensorType>(piece.getType());
  if (!type || !isStaticRank4(type) ||
      type.getElementType() != whole.getElementType())
    return false;
  ArrayRef<int64_t> p = type.getShape(), w = whole.getShape();
  return p[0] == w[0] && p[2] == w[2] && p[3] == w[3] && offset >= 0 &&
         offset + p[1] <= w[1];
}

std::optional<ChannelConcat> matchChannelConcat(Value value) {
  auto whole = dyn_cast<RankedTensorType>(value.getType());
  if (!whole || !isStaticRank4(whole) || !value.hasOneUse())
    return std::nullopt;
  ChannelConcat concat;
  if (auto op = value.getDefiningOp<ConcatOp>()) {
    if (op.getAxis() != 1 || op.getInputs().size() != 2)
      return std::nullopt;
    concat.first = op.getInputs()[0];
    concat.second = op.getInputs()[1];
    concat.ops.push_back(op);
  } else if (auto last = value.getDefiningOp<tensor::InsertSliceOp>()) {
    // insert_slice(second into insert_slice(first into tensor.empty)), each
    // a whole channel block at a compile-time offset.
    auto firstInsert = last.getDest().getDefiningOp<tensor::InsertSliceOp>();
    if (!firstInsert || !firstInsert.getResult().hasOneUse() ||
        firstInsert.getResult().getType() != whole)
      return std::nullopt;
    auto init = firstInsert.getDest().getDefiningOp<tensor::EmptyOp>();
    if (!init)
      return std::nullopt;
    // The channel offset of an insertion that writes a whole block.
    auto channelOffset =
        [&](tensor::InsertSliceOp insert) -> std::optional<int64_t> {
      auto source = dyn_cast<RankedTensorType>(insert.getSource().getType());
      if (!source || !isStaticRank4(source))
        return std::nullopt;
      std::optional<int64_t> channel;
      for (int64_t dim : llvm::seq<int64_t>(4)) {
        auto offset = getConstantIntValue(insert.getMixedOffsets()[dim]);
        auto size = getConstantIntValue(insert.getMixedSizes()[dim]);
        auto stride = getConstantIntValue(insert.getMixedStrides()[dim]);
        if (!offset || !size || !stride || *stride != 1 ||
            *size != source.getDimSize(dim) || (dim != 1 && *offset != 0))
          return std::nullopt;
        if (dim == 1)
          channel = *offset;
      }
      return channel;
    };
    std::optional<int64_t> a = channelOffset(firstInsert),
                           b = channelOffset(last);
    if (!a || !b)
      return std::nullopt;
    Value pieceA = firstInsert.getSource(), pieceB = last.getSource();
    if (*a > *b) {
      std::swap(a, b);
      std::swap(pieceA, pieceB);
    }
    concat.first = pieceA;
    concat.second = pieceB;
    if (*a != 0 || *b != cast<RankedTensorType>(pieceA.getType()).getDimSize(1))
      return std::nullopt;
    concat.ops.append(
        {last.getOperation(), firstInsert.getOperation(), init.getOperation()});
  } else {
    return std::nullopt;
  }
  const int64_t c0 =
      isStaticRank4(concat.first.getType())
          ? cast<RankedTensorType>(concat.first.getType()).getDimSize(1)
          : -1;
  if (c0 <= 0 || !isChannelPiece(concat.first, whole, 0) ||
      !isChannelPiece(concat.second, whole, c0) ||
      c0 + cast<RankedTensorType>(concat.second.getType()).getDimSize(1) !=
          whole.getDimSize(1))
    return std::nullopt;
  return concat;
}

SmallVector<int64_t, 4> i64Values(ArrayAttr attr) {
  SmallVector<int64_t, 4> values;
  for (Attribute a : attr)
    values.push_back(cast<IntegerAttr>(a).getInt());
  return values;
}

// The bytes of filter channels [begin, begin + count) of a row-major
// [K, C, kh, kw] filter.
SmallVector<char> sliceFilterChannels(ArrayRef<char> bytes, int64_t k,
                                      int64_t c, int64_t window, int64_t begin,
                                      int64_t count, size_t elementBytes) {
  const size_t rowBytes = static_cast<size_t>(c * window) * elementBytes;
  const size_t skip = static_cast<size_t>(begin * window) * elementBytes;
  const size_t take = static_cast<size_t>(count * window) * elementBytes;
  SmallVector<char> out(static_cast<size_t>(k) * take);
  for (int64_t row : llvm::seq<int64_t>(k))
    std::memcpy(out.data() + row * take, bytes.data() + row * rowBytes + skip,
                take);
  return out;
}

struct SplitConvOverConcatPass
    : public impl::SplitConvOverConcatPassBase<SplitConvOverConcatPass> {
  using impl::SplitConvOverConcatPassBase<
      SplitConvOverConcatPass>::SplitConvOverConcatPassBase;

  // Whether `conv` is to be split, and over which concat.
  std::optional<ChannelConcat> match(ConvOp conv, bool &winogradForm) {
    auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
    auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
    auto output = dyn_cast<RankedTensorType>(conv.getOutput().getType());
    if (!input || !weights || !output || !isStaticRank4(input) ||
        !isStaticRank4(weights) || !isStaticRank4(output) ||
        conv.getGroup() != 1 || conv->getNumResults() != 1)
      return std::nullopt;
    // The extra rounding is that of the element type the kernels compute
    // in; the layout the split is for exists for 16-bit floats.
    Type element = input.getElementType();
    if (!element.isF16() || weights.getElementType() != element ||
        output.getElementType() != element)
      return std::nullopt;
    if (!conv.getWeights().getDefiningOp<ConstantOp>() ||
        weights.getDimSize(1) != input.getDimSize(1))
      return std::nullopt;
    std::optional<ChannelConcat> concat = matchChannelConcat(conv.getInput());
    if (!concat)
      return std::nullopt;
    const int64_t c0 =
        cast<RankedTensorType>(concat->first.getType()).getDimSize(1);
    const int64_t c1 =
        cast<RankedTensorType>(concat->second.getType()).getDimSize(1);
    // Each piece must fill whole vector loads, so that it can be stored
    // channels-last on its own.
    const int64_t elementBytes = element.getIntOrFloatBitWidth() / 8;
    if (vectorBytes > 0 && ((c0 * elementBytes) % vectorBytes != 0 ||
                            (c1 * elementBytes) % vectorBytes != 0))
      return std::nullopt;
    // The partial result is stored and read once more: each half must do
    // enough work per output element to pay for that.
    const int64_t window = weights.getDimSize(2) * weights.getDimSize(3);
    if (window * std::min(c0, c1) < minWindowChannels)
      return std::nullopt;
    // A conv the Winograd gate admits reads the concat buffer in place, and
    // a piece it admits would become a Winograd conv: such a conv is split
    // only on request.
    ArrayRef<int64_t> x = input.getShape();
    const int64_t k = weights.getDimSize(0);
    winogradForm =
        winograd &&
        i64Values(conv.getKernelShape()) == SmallVector<int64_t, 4>{3, 3} &&
        i64Values(conv.getStrides()) == SmallVector<int64_t, 4>{1, 1} &&
        i64Values(conv.getDilations()) == SmallVector<int64_t, 4>{1, 1} &&
        i64Values(conv.getPads()) == SmallVector<int64_t, 4>{1, 1, 1, 1} &&
        (winogradGateAdmits(layoutParams, x[1], k, x[2], x[3],
                            channelsLastGate) ||
         winogradGateAdmits(layoutParams, c0, k, x[2], x[3],
                            channelsLastGate) ||
         winogradGateAdmits(layoutParams, c1, k, x[2], x[3], channelsLastGate));
    if (winogradForm && !splitWinograd)
      return std::nullopt;
    return concat;
  }

  void runOnOperation() override {
    struct Candidate {
      ConvOp conv;
      ChannelConcat concat;
      bool winogradForm;
    };
    SmallVector<Candidate> candidates;
    getOperation().walk([&](ConvOp conv) {
      bool winogradForm = false;
      if (std::optional<ChannelConcat> concat = match(conv, winogradForm))
        candidates.push_back({conv, *concat, winogradForm});
    });
    IRRewriter rewriter(&getContext());
    unsigned split = 0, splitWinogradForm = 0;
    for (Candidate &candidate : candidates) {
      ConvOp conv = candidate.conv;
      auto weightsType = cast<RankedTensorType>(conv.getWeights().getType());
      auto resultType = cast<RankedTensorType>(conv->getResult(0).getType());
      const size_t elementBytes =
          weightsType.getElementType().getIntOrFloatBitWidth() / 8;
      FailureOr<DenseElementsAttr> data = readConstantData(
          conv.getWeights().getDefiningOp<ConstantOp>(), weightsType);
      if (failed(data))
        continue;
      SmallVector<char> bytes;
      {
        ArrayRef<char> raw = data->getRawData();
        if (data->isSplat())
          for (int64_t i = 0, e = weightsType.getNumElements(); i < e; ++i)
            bytes.append(raw.begin(), raw.begin() + elementBytes);
        else
          bytes.assign(raw.begin(), raw.end());
      }
      ArrayRef<int64_t> w = weightsType.getShape();
      const int64_t c0 =
          cast<RankedTensorType>(candidate.concat.first.getType())
              .getDimSize(1);
      const int64_t c1 = w[1] - c0;
      Location loc = conv.getLoc();
      rewriter.setInsertionPoint(conv);
      auto filter = [&](int64_t begin, int64_t count) -> Value {
        auto type = RankedTensorType::get({w[0], count, w[2], w[3]},
                                          weightsType.getElementType());
        return ConstantOp::create(
                   rewriter, loc, type,
                   DenseElementsAttr::getFromRawBuffer(
                       type, sliceFilterChannels(bytes, w[0], w[1], w[2] * w[3],
                                                 begin, count, elementBytes)))
            .getResult();
      };
      // The partial conv is the one that needs no residual: the piece a
      // reader takes through a view (an upsample) when exactly one is,
      // else the first.
      const bool secondIsPartial =
          isa_and_present<ResizeOp>(candidate.concat.second.getDefiningOp()) &&
          !isa_and_present<ResizeOp>(candidate.concat.first.getDefiningOp());
      Value partialInput =
          secondIsPartial ? candidate.concat.second : candidate.concat.first;
      Value finalInput =
          secondIsPartial ? candidate.concat.first : candidate.concat.second;
      Value partialFilter = secondIsPartial ? filter(c0, c1) : filter(0, c0);
      Value finalFilter = secondIsPartial ? filter(0, c0) : filter(c0, c1);

      auto makeConv = [&](Value input, Value weights, Value bias,
                          Value init) -> Value {
        SmallVector<Value> operands = {conv.getCtx(), input, weights};
        if (bias)
          operands.push_back(bias);
        operands.push_back(init);
        return ConvOp::create(rewriter, loc, TypeRange{resultType}, operands,
                              conv->getAttrs())
            ->getResult(0);
      };
      auto empty = [&]() -> Value {
        return tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                       resultType.getElementType());
      };
      // A Winograd-form partial conv gets a zero bias: the Winograd
      // instances built for a shape class need one, and it adds nothing.
      Value partialBias;
      if (candidate.winogradForm && conv.getBias()) {
        auto biasType =
            RankedTensorType::get({w[0]}, weightsType.getElementType());
        SmallVector<char> zeros(static_cast<size_t>(w[0]) * elementBytes, 0);
        partialBias = ConstantOp::create(
                          rewriter, loc, biasType,
                          DenseElementsAttr::getFromRawBuffer(biasType, zeros))
                          .getResult();
      }
      Value partial =
          makeConv(partialInput, partialFilter, partialBias, empty());
      Value last =
          makeConv(finalInput, finalFilter, conv.getBias(), conv.getOutput());
      Value sum = AddOp::create(rewriter, loc, resultType, conv.getCtx(), last,
                                partial, empty())
                      ->getResult(0);
      rewriter.replaceOp(conv, sum);
      // The concat, which the conv alone read.
      for (Operation *op : candidate.concat.ops) {
        if (!op->use_empty())
          break;
        rewriter.eraseOp(op);
      }
      ++split;
      splitWinogradForm += candidate.winogradForm ? 1 : 0;
    }
    if (verbose && split)
      llvm::errs() << "[concat-split] " << getOperation().getSymName() << ": "
                   << split << " convs split over a two-input concat ("
                   << splitWinogradForm << " in the Winograd form)\n";
  }
};

} // namespace
} // namespace mlir::hip
