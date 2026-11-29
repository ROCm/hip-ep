/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "OnnxToHipUtils.h"
#include <cmath>

namespace mlir::hip {
namespace {
struct PagedMropeAttentionToHip : RewritePattern {
  PagedMropeAttentionToHip(MLIRContext *ctx)
      : RewritePattern("onnx.Custom", 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto name = op->getAttrOfType<StringAttr>("function_name");
    auto domain = op->getAttrOfType<StringAttr>("domain_name");
    if (!name || name.getValue() != "PagedAttentionMRoPE" || !domain ||
        domain.getValue() != "hip.internal" ||
        !isSupportedPagedAttentionVariant(op, true))
      return failure();
    auto slot = [&](unsigned i) -> Value {
      Value value = op->getOperand(i);
      return isa<NoneType>(value.getType()) ? Value{} : value;
    };
    if (!slot(8) || !slot(9) || !slot(17))
      return rewriter.notifyMatchFailure(
          op, "fused MRoPE requires tables and positions");
    auto rotary = op->getAttrOfType<IntegerAttr>("rotary_dim");
    auto sections = op->getAttrOfType<ArrayAttr>("mrope_section");
    auto layout = op->getAttrOfType<IntegerAttr>("mrope_layout");
    auto rotaryScale = op->getAttrOfType<FloatAttr>("mrope_scale");
    auto query = cast<RankedTensorType>(slot(0).getType());
    const int64_t dimension =
        query.getDimSize(1) /
        op->getAttrOfType<IntegerAttr>("num_heads").getInt();
    if (!rotary || rotary.getInt() <= 0 || rotary.getInt() > dimension ||
        (rotary.getInt() & 1) || !sections || sections.size() != 3 || !layout ||
        (layout.getInt() != 0 && layout.getInt() != 1) || !rotaryScale ||
        !std::isfinite(rotaryScale.getValueAsDouble()))
      return rewriter.notifyMatchFailure(op, "invalid fused MRoPE attributes");
    SmallVector<int64_t> widths;
    int64_t sum = 0;
    for (Attribute attr : sections) {
      auto value = dyn_cast<IntegerAttr>(attr);
      if (!value || value.getInt() < 0 || value.getInt() > rotary.getInt() / 2)
        return rewriter.notifyMatchFailure(op, "invalid MRoPE section");
      widths.push_back(value.getInt());
      sum += value.getInt();
    }
    if (sum != rotary.getInt() / 2)
      return rewriter.notifyMatchFailure(
          op, "MRoPE sections must sum to rotary_dim/2");
    SmallVector<RankedTensorType> outputs;
    for (Value result : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type || !type.getElementType().isF16())
        return rewriter.notifyMatchFailure(op,
                                           "ranked f16 outputs are required");
      outputs.push_back(type);
    }
    if (outputs[1] != slot(3).getType() || outputs[2] != slot(4).getType())
      return rewriter.notifyMatchFailure(
          op, "cache output types must match inputs");
    auto context = getContextArg(op, rewriter);
    if (failed(context))
      return failure();
    Location loc = op->getLoc();
    OperationState state(loc, "hip.paged_mrope_attention");
    state.addOperands({*context, slot(0), slot(1), slot(2), slot(3), slot(4),
                       slot(5), slot(6), slot(7), slot(8), slot(9), slot(17)});
    if (Value hint = slot(16))
      state.addOperands(hint);
    state.addOperands({createEmptyTensor(rewriter, loc, outputs[0], slot(0)),
                       createEmptyTensor(rewriter, loc, outputs[1], slot(3)),
                       createEmptyTensor(rewriter, loc, outputs[2], slot(4))});
    state.addTypes(outputs);
    for (StringRef name : {"num_heads", "kv_num_heads", "local_window_size"})
      if (auto value = op->getAttrOfType<IntegerAttr>(name))
        state.addAttribute(name, rewriter.getI64IntegerAttr(value.getInt()));
    state.addAttribute("rotary_dim",
                       rewriter.getI64IntegerAttr(rotary.getInt()));
    state.addAttribute("mrope_section", rewriter.getI64ArrayAttr(widths));
    state.addAttribute("mrope_layout",
                       rewriter.getI64IntegerAttr(layout.getInt()));
    state.addAttribute("mrope_scale", rewriter.getF32FloatAttr(
                                          rotaryScale.getValueAsDouble()));
    if (auto scale = op->getAttrOfType<FloatAttr>("scale"))
      state.addAttribute("scale",
                         rewriter.getF32FloatAttr(scale.getValueAsDouble()));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};
} // namespace
void populatePagedMropeAttentionConversionPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *ctx) {
  patterns.add<PagedMropeAttentionToHip>(ctx);
}
} // namespace mlir::hip
