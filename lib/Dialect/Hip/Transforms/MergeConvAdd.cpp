/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- MergeConvAdd.cpp - conv(a) + conv(b) as conv(concat(a, b)) ---------===//
//
// A convolution is linear in its input channels, so the sum of two convs is
// one conv over the channel concat of their inputs, with the filters side by
// side:
//
//   conv(a, Wa, ba) + conv(b, Wb, bb) = conv(concat(a, b), [Wa | Wb], ba + bb)
//
// Before:
//   %m = hip.conv(%ctx) ins(%a, %wa, %ba : ...) outs(%e0 : ...)
//   %s = hip.conv(%ctx) ins(%b, %wb, %bb : ...) outs(%e1 : ...)
//   %y = hip.add(%ctx) ins(%m, %s : ...) outs(%e2 : ...)
// After:
//   %c0 = tensor.insert_slice %a into %empty[0, 0, 0, 0] ...
//   %c  = tensor.insert_slice %b into %c0[0, Ca, 0, 0] ...
//   %y  = hip.conv(%ctx) ins(%c, %w, %bias : ...) outs(%e2 : ...)
//
// Two 1x1 convs without padding may differ in stride (the projection
// shortcut of a residual block): each then reads its input sampled at its
// stride, a tensor.extract_slice with that step, and the conv has stride 1.
//
// The concat of a batch of 1 is a contiguous channel range per input, which
// the producer of the input writes in place; an input that has no producer
// to retarget (a sampled input, a view) is copied. The cost rule of
// ConvFusion.h weighs those copies, and the channels-first reads of the
// other kernels on the inputs, against the kernel the rewrite removes.
// This pass is the inverse of hip-split-conv-over-concat; the derived mark
// keeps a site from going back and forth.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "ConvFusion.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/ADT/APFloat.h>
#include <llvm/Support/Format.h>
#include <llvm/Support/raw_ostream.h>

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_MERGECONVADDPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

using namespace convfusion;

namespace {

SmallVector<int64_t, 4> i64Values(ArrayAttr attr) {
  SmallVector<int64_t, 4> values;
  for (Attribute a : attr)
    values.push_back(cast<IntegerAttr>(a).getInt());
  return values;
}

bool allEqual(ArrayRef<int64_t> values, int64_t value) {
  return llvm::all_of(values, [&](int64_t v) { return v == value; });
}

/// The payload bytes of \p constant, a splat expanded.
FailureOr<SmallVector<char>> readBytes(ConstantOp constant) {
  auto type = cast<RankedTensorType>(constant.getType());
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return failure();
  ArrayRef<char> raw = data->getRawData();
  if (!data->isSplat())
    return SmallVector<char>(raw.begin(), raw.end());
  const size_t elementBytes = (type.getElementTypeBitWidth() + 7) / 8;
  SmallVector<char> bytes;
  for (int64_t i = 0, e = type.getNumElements(); i < e; ++i)
    bytes.append(raw.begin(), raw.begin() + elementBytes);
  return bytes;
}

/// One conv of the sum.
struct Term {
  ConvOp conv;
  ConstantOp weights;
  ConstantOp bias; // null: none
  SmallVector<int64_t, 4> strides;
  /// The conv reads its input at this step in H and W with stride 1.
  bool sampled = false;
};

struct Site {
  AddOp add;
  Term first, second;
  SiteCost cost;
  unsigned copies = 0;
};

std::optional<Term> asTerm(Value value, RankedTensorType resultType) {
  auto conv = value.getDefiningOp<ConvOp>();
  if (!conv || !value.hasOneUse() || conv->getNumResults() != 1 ||
      conv.getGroup() != 1 || isDerived(conv) || value.getType() != resultType)
    return std::nullopt;
  auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  if (!input || !weights || !isStaticRank4(input) || !isStaticRank4(weights) ||
      input.getDimSize(0) != 1 || weights.getDimSize(1) != input.getDimSize(1))
    return std::nullopt;
  Type element = resultType.getElementType();
  if (input.getElementType() != element || weights.getElementType() != element)
    return std::nullopt;
  Term term;
  term.conv = conv;
  term.weights = conv.getWeights().getDefiningOp<ConstantOp>();
  if (!term.weights || !conv.getOutput().getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;
  if (Value bias = conv.getBias()) {
    term.bias = bias.getDefiningOp<ConstantOp>();
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!term.bias || !biasType || biasType.getRank() != 1 ||
        biasType.getDimSize(0) != weights.getDimSize(0) ||
        biasType.getElementType() != element)
      return std::nullopt;
  }
  term.strides = i64Values(conv.getStrides());
  return term;
}

struct MergeConvAddPass : public impl::MergeConvAddPassBase<MergeConvAddPass> {
  using impl::MergeConvAddPassBase<MergeConvAddPass>::MergeConvAddPassBase;

  std::optional<Site> match(AddOp add, const ConvFusionParams &params) {
    auto resultType = dyn_cast<RankedTensorType>(add->getResult(0).getType());
    if (!resultType || !isStaticRank4(resultType) ||
        !isa<FloatType>(resultType.getElementType()) ||
        resultType.getElementTypeBitWidth() % 8 != 0)
      return std::nullopt;
    Value lhs = add->getOperand(1), rhs = add->getOperand(2);
    if (lhs == rhs)
      return std::nullopt;
    std::optional<Term> first = asTerm(lhs, resultType);
    std::optional<Term> second = asTerm(rhs, resultType);
    if (!first || !second)
      return std::nullopt;
    ConvOp a = first->conv, b = second->conv;
    // One block, so that both inputs are in scope at the add. The same
    // tensor twice would be a conv with the sum of the filters instead.
    if (a->getBlock() != add->getBlock() || b->getBlock() != add->getBlock() ||
        !add->getOperand(3).getDefiningOp<tensor::EmptyOp>() ||
        a.getCtx() != b.getCtx() || a.getInput() == b.getInput() ||
        a.getKernelShape() != b.getKernelShape() ||
        a.getPads() != b.getPads() || a.getDilations() != b.getDilations() ||
        static_cast<bool>(first->bias) != static_cast<bool>(second->bias))
      return std::nullopt;
    auto inputA = cast<RankedTensorType>(a.getInput().getType());
    auto inputB = cast<RankedTensorType>(b.getInput().getType());
    if (first->strides != second->strides) {
      // A 1x1 conv without padding of stride s reads every s-th element.
      if (!allEqual(i64Values(a.getKernelShape()), 1) ||
          !allEqual(i64Values(a.getPads()), 0) || first->strides.size() != 2 ||
          second->strides.size() != 2)
        return std::nullopt;
      first->sampled = !allEqual(first->strides, 1);
      second->sampled = !allEqual(second->strides, 1);
    } else if (inputA.getDimSize(2) != inputB.getDimSize(2) ||
               inputA.getDimSize(3) != inputB.getDimSize(3)) {
      return std::nullopt;
    }
    Site site{add, *first, *second, {}, 0};
    // The inputs of the concat are stored channels-first: the other kernels
    // that read them pay for it.
    SmallVector<InputCopy, 2> copies;
    unsigned channelsFirstReads = 0;
    for (Term term : {site.first, site.second}) {
      ConvOp conv = term.conv;
      Value input = conv.getInput();
      if (term.sampled) {
        auto type = cast<RankedTensorType>(input.getType());
        copies.push_back({type.getDimSize(1) * resultType.getDimSize(2) *
                              resultType.getDimSize(3) *
                              (type.getElementTypeBitWidth() / 8),
                          true});
      } else if (int64_t bytes = concatInputCopyBytes(input)) {
        copies.push_back({bytes, false});
      }
      channelsFirstReads += kernelReaders(input, conv);
    }
    site.copies = copies.size();
    site.cost = siteCost(params, copies, channelsFirstReads);
    return site;
  }

  /// The filters side by side and the summed bias, as new constants.
  bool mergedConstants(Site site, IRRewriter &rewriter, Value &weights,
                       Value &bias) {
    FailureOr<SmallVector<char>> wa = readBytes(site.first.weights);
    FailureOr<SmallVector<char>> wb = readBytes(site.second.weights);
    if (failed(wa) || failed(wb))
      return false;
    auto typeA = cast<RankedTensorType>(site.first.weights.getType());
    auto typeB = cast<RankedTensorType>(site.second.weights.getType());
    const int64_t k = typeA.getDimSize(0);
    Type element = typeA.getElementType();
    SmallVector<char> biasBytes;
    if (site.first.bias) {
      auto biasType = cast<RankedTensorType>(site.first.bias.getType());
      FailureOr<DenseElementsAttr> ba =
          readConstantData(site.first.bias, biasType);
      FailureOr<DenseElementsAttr> bb =
          readConstantData(site.second.bias, biasType);
      if (failed(ba) || failed(bb))
        return false;
      // Summed in double and rounded to the element type once.
      const llvm::fltSemantics &semantics =
          cast<FloatType>(element).getFloatSemantics();
      auto itA = ba->value_begin<APFloat>(), itB = bb->value_begin<APFloat>();
      for (int64_t i = 0; i < k; ++i, ++itA, ++itB) {
        bool lossy = false;
        APFloat x = *itA, y = *itB;
        x.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lossy);
        y.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &lossy);
        APFloat sum(x.convertToDouble() + y.convertToDouble());
        sum.convert(semantics, APFloat::rmNearestTiesToEven, &lossy);
        const APInt bits = sum.bitcastToAPInt();
        const uint64_t raw = bits.getZExtValue();
        biasBytes.append(reinterpret_cast<const char *>(&raw),
                         reinterpret_cast<const char *>(&raw) +
                             bits.getBitWidth() / 8);
      }
    }
    Location loc = site.add.getLoc();
    auto mergedType =
        RankedTensorType::get({k, typeA.getDimSize(1) + typeB.getDimSize(1),
                               typeA.getDimSize(2), typeA.getDimSize(3)},
                              element);
    weights =
        ConstantOp::create(rewriter, loc, mergedType,
                           DenseElementsAttr::getFromRawBuffer(
                               mergedType, concatFilterChannels(*wa, *wb, k)))
            .getResult();
    if (site.first.bias) {
      auto biasType = cast<RankedTensorType>(site.first.bias.getType());
      bias = ConstantOp::create(
                 rewriter, loc, biasType,
                 DenseElementsAttr::getFromRawBuffer(biasType, biasBytes))
                 .getResult();
    }
    return true;
  }

  void rewrite(Site site, IRRewriter &rewriter) {
    AddOp add = site.add;
    Location loc = add.getLoc();
    auto resultType = cast<RankedTensorType>(add->getResult(0).getType());
    rewriter.setInsertionPoint(add);
    Value weights, bias;
    if (!mergedConstants(site, rewriter, weights, bias))
      return;
    Type element = resultType.getElementType();
    const int64_t outH = resultType.getDimSize(2);
    const int64_t outW = resultType.getDimSize(3);
    // Each input as the conv reads it.
    SmallVector<Value, 2> pieces;
    for (Term term : {site.first, site.second}) {
      Value input = term.conv.getInput();
      if (term.sampled) {
        auto type = cast<RankedTensorType>(input.getType());
        auto sampledType =
            RankedTensorType::get({1, type.getDimSize(1), outH, outW}, element);
        auto attrs = [&](ArrayRef<int64_t> values) {
          SmallVector<OpFoldResult, 4> out;
          for (int64_t v : values)
            out.push_back(rewriter.getIndexAttr(v));
          return out;
        };
        input = tensor::ExtractSliceOp::create(
            rewriter, loc, sampledType, input, attrs({0, 0, 0, 0}),
            attrs({1, type.getDimSize(1), outH, outW}),
            attrs({1, 1, term.strides[0], term.strides[1]}));
      }
      pieces.push_back(input);
    }
    auto pieceType = [&](unsigned i) {
      return cast<RankedTensorType>(pieces[i].getType());
    };
    const int64_t ca = pieceType(0).getDimSize(1);
    const int64_t cb = pieceType(1).getDimSize(1);
    auto concatType = RankedTensorType::get(
        {1, ca + cb, pieceType(0).getDimSize(2), pieceType(0).getDimSize(3)},
        element);
    Value concat =
        tensor::EmptyOp::create(rewriter, loc, concatType.getShape(), element);
    int64_t offset = 0;
    for (Value piece : pieces) {
      auto type = cast<RankedTensorType>(piece.getType());
      SmallVector<OpFoldResult, 4> offsets, sizes, strides;
      for (int64_t dim : llvm::seq<int64_t>(4)) {
        offsets.push_back(rewriter.getIndexAttr(dim == 1 ? offset : 0));
        sizes.push_back(rewriter.getIndexAttr(type.getDimSize(dim)));
        strides.push_back(rewriter.getIndexAttr(1));
      }
      concat = tensor::InsertSliceOp::create(rewriter, loc, piece, concat,
                                             offsets, sizes, strides);
      offset += type.getDimSize(1);
    }
    ConvOp firstConv = site.first.conv, secondConv = site.second.conv;
    NamedAttrList attrs(firstConv->getAttrs());
    if (site.first.sampled || site.second.sampled)
      attrs.set("strides", rewriter.getI64ArrayAttr({1, 1}));
    SmallVector<Value> operands = {firstConv.getCtx(), concat, weights};
    if (bias)
      operands.push_back(bias);
    operands.push_back(add->getOperand(3));
    ConvOp merged = ConvOp::create(rewriter, loc, TypeRange{resultType},
                                   operands, attrs.getAttrs());
    markDerived(merged);
    rewriter.replaceOp(add, merged->getResult(0));
    for (ConvOp conv : {firstConv, secondConv}) {
      SmallVector<Value, 3> dead = {conv.getWeights(), conv.getOutput()};
      if (Value b = conv.getBias())
        dead.push_back(b);
      rewriter.eraseOp(conv);
      for (Value value : dead)
        if (value.use_empty())
          rewriter.eraseOp(value.getDefiningOp());
    }
  }

  void runOnOperation() override {
    const std::optional<ConvFusionParams> params = fusionParams(layoutParams);
    if (!params)
      return;
    SmallVector<Site> sites;
    getOperation().walk([&](AddOp add) {
      std::optional<Site> site = match(add, *params);
      if (!site)
        return;
      const bool merge =
          params->force || site->cost.mergeGainUs() > params->marginUs;
      if (verbose) {
        auto in = [](Term term) {
          return cast<RankedTensorType>(term.conv.getInput().getType())
              .getDimSize(1);
        };
        auto type = cast<RankedTensorType>(add->getResult(0).getType());
        llvm::errs() << "[conv-add] site " << in(site->first) << "+"
                     << in(site->second) << "->" << type.getDimSize(1) << " @"
                     << type.getDimSize(2) << "x" << type.getDimSize(3) << ": "
                     << site->copies << " copied inputs, one conv "
                     << llvm::format("%.1f", site->cost.oneConvUs)
                     << " us, two "
                     << llvm::format("%.1f", site->cost.twoConvUs)
                     << " us: " << (merge ? "merged" : "kept") << "\n";
      }
      if (merge)
        sites.push_back(*site);
    });
    IRRewriter rewriter(&getContext());
    // Each conv has the add as its one reader, so no two sites share an op.
    for (const Site &site : sites)
      rewrite(site, rewriter);
  }
};

} // namespace
} // namespace mlir::hip
