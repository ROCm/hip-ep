/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../ResizeLayout.h"
#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// hip.resize -> wrap_resize runtime call
//===----------------------------------------------------------------------===//
//
// The kernel takes a copied prefix (N, C) and a trailing window of
// spatial_rank axes (1..3).  planHipResizeLaunch chooses that split from
// which extents change, and which axes have a kept scale other than 1:
//
//   NCHW  1x3x16x16 -> 1x3x32x32 : N, C,     spatial_rank=2, (H, W)
//   NHWC  1x16x16x3 -> 1x32x32x3 : N, C=1,   spatial_rank=3, (H, W, C)
//
// An empty prefix slot is the constant 1, so it does not add a tensor axis.
// A window axis whose extents match is copied.  Dynamic prefix dims and
// dynamic window dims are read from the memref descriptor.  The kernel
// recovers per-axis scale from those extents, unless the op carries
// `scales` or `runtime_scales`; then the window's scales go to
// wrap_resize_scaled (0 for an unused window slot, which keeps the extent
// ratio).
//
// Runtime ABI:
//   wrap_resize(state, input, output,
//               data_type,
//               spatial_rank,
//               N, C,
//               in0..2, out0..2,
//               mode, coord_transform, nearest_mode)
//   -> i32
//   wrap_resize_scaled(<same arguments>, scale0..2 : f64) -> i32

struct ResizeOpLowering : public ConvertOpToLLVMPattern<ResizeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ResizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64 = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    auto inputType = cast<MemRefType>(op.getInput().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    // A sizes-vector resize records the launch it already proved. The memref
    // types alone still show a static input extent beside a dynamic output
    // extent, which planHipResizeLaunch rejects.
    std::optional<HipResizeLaunch> launch;
    if (auto prefixAttr = op->getAttrOfType<IntegerAttr>("prefix_count")) {
      auto spatialAttr = op->getAttrOfType<IntegerAttr>("spatial_rank");
      if (!spatialAttr)
        return rewriter.notifyMatchFailure(op, "missing spatial_rank");
      int64_t prefix = prefixAttr.getInt();
      int64_t spatial = spatialAttr.getInt();
      if (prefix < 0 || prefix > 2 || spatial < 1 || spatial > 3 ||
          prefix + spatial != outputType.getRank())
        return rewriter.notifyMatchFailure(op, "invalid resize launch");
      launch = HipResizeLaunch{prefix, spatial};
    } else {
      SmallVector<double, 5> scaleValues;
      if (ArrayAttr scales = op.getScalesAttr())
        for (Attribute scale : scales)
          scaleValues.push_back(cast<FloatAttr>(scale).getValueAsDouble());
      launch = planHipResizeLaunch(inputType, outputType,
                                   /*hostExtents=*/false, scaleValues);
    }
    if (!launch)
      return rewriter.notifyMatchFailure(
          op, "expected a copied prefix of at most 2 axes and a trailing "
              "window of 1..3 axes");

    // Nearest (mode 0) only copies.
    int64_t dataType = op.getMode() == 0
                           ? getCopiedDataType(inputType.getElementType())
                           : getHipdnnDataType(inputType.getElementType());
    bool floatType = dataType == HIPDNN_EP_DATATYPE_FLOAT ||
                     dataType == HIPDNN_EP_DATATYPE_HALF ||
                     dataType == HIPDNN_EP_DATATYPE_BFLOAT16 ||
                     dataType == HIPDNN_EP_DATATYPE_DOUBLE;
    bool int8Type = dataType == HIPDNN_EP_DATATYPE_INT8 ||
                    dataType == HIPDNN_EP_DATATYPE_UINT8;
    if (!floatType && !int8Type)
      return rewriter.notifyMatchFailure(
          op, "Resize: float, int8, uint8, or nearest uint32 or uint64 "
              "element type");

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    // A packed concat slot is a subview: same base as the concat buffer, with
    // a non-zero descriptor offset. The kernel writes densely from the pointer
    // it is given, so that offset has to be applied here.
    Value outputPtr = extractMemRefDataPtr(adaptor.getOutput(), outputType,
                                           getTypeConverter(), rewriter, loc);
    if (!outputPtr)
      return rewriter.notifyMatchFailure(op, "resize output pointer");

    Value inputDesc = adaptor.getInput();
    Value outputDesc = adaptor.getOutput();
    Value one = createI64(1);

    Value N = launch->prefixCount > 0
                  ? getMemRefDimSize(inputType, 0, inputDesc, rewriter, loc)
                  : one;
    Value C = launch->prefixCount > 1
                  ? getMemRefDimSize(inputType, 1, inputDesc, rewriter, loc)
                  : one;

    SmallVector<Value, 3> inSpatial(3, one);
    SmallVector<Value, 3> outSpatial(3, one);
    for (int64_t i : llvm::seq<int64_t>(launch->spatialRank)) {
      int64_t axis = launch->prefixCount + i;
      inSpatial[i] =
          getMemRefDimSize(inputType, axis, inputDesc, rewriter, loc);
      outSpatial[i] =
          getMemRefDimSize(outputType, axis, outputDesc, rewriter, loc);
    }

    Value mode = createI64(op.getMode());
    Value coord = createI64(op.getCoordTransform());
    Value nearest = createI64(op.getNearestMode());
    Value spatialRankV = createI64(launch->spatialRank);
    Value dataTypeV = createI64(dataType);

    SmallVector<Type, 16> paramTypes;
    SmallVector<Value, 16> args;
    auto addPtr = [&](Value v) {
      paramTypes.push_back(ptrType);
      args.push_back(v);
    };
    auto addI64 = [&](Value v) {
      paramTypes.push_back(i64Type);
      args.push_back(v);
    };

    addPtr(statePtr);
    addPtr(inputPtr);
    addPtr(outputPtr);
    addI64(dataTypeV);
    addI64(spatialRankV);
    addI64(N);
    addI64(C);
    addI64(inSpatial[0]);
    addI64(inSpatial[1]);
    addI64(inSpatial[2]);
    addI64(outSpatial[0]);
    addI64(outSpatial[1]);
    addI64(outSpatial[2]);
    addI64(mode);
    addI64(coord);
    addI64(nearest);

    const char *callee = kWrapResize;
    ValueRange runtimeScales = adaptor.getRuntimeScales();
    if (!runtimeScales.empty()) {
      if (static_cast<int64_t>(runtimeScales.size()) != launch->spatialRank)
        return rewriter.notifyMatchFailure(
            op, "runtime_scales length != spatial_rank");
      Type f64Type = rewriter.getF64Type();
      Value unused = LLVM::ConstantOp::create(rewriter, loc, f64Type,
                                              rewriter.getF64FloatAttr(0.0));
      for (int64_t i : llvm::seq<int64_t>(3)) {
        paramTypes.push_back(f64Type);
        args.push_back(i < launch->spatialRank ? runtimeScales[i] : unused);
      }
      callee = kWrapResizeScaled;
    } else if (ArrayAttr scales = op.getScalesAttr()) {
      if (static_cast<int64_t>(scales.size()) != outputType.getRank())
        return rewriter.notifyMatchFailure(op, "scales length != rank");
      Type f64Type = rewriter.getF64Type();
      for (int64_t i : llvm::seq<int64_t>(3)) {
        double scale = 0.0;
        if (i < launch->spatialRank)
          scale = cast<FloatAttr>(scales[launch->prefixCount + i])
                      .getValueAsDouble();
        paramTypes.push_back(f64Type);
        args.push_back(LLVM::ConstantOp::create(
            rewriter, loc, f64Type, rewriter.getF64FloatAttr(scale)));
      }
      callee = kWrapResizeScaled;
    }

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, callee, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateResizeLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.add<ResizeOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
