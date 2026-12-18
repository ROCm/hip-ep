/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "mlir/IR/Matchers.h"

namespace mlir {
namespace hip {
namespace {

// hip.gather(handle, indices, table, output)
/// A row window's output is [data dims before the axis, the indices, the
/// window]: every extent known on both sides must agree (the runtime writes
/// that many elements).
static bool rowWindowOuterDimsMatch(MemRefType data, MemRefType indices,
                                    MemRefType output, int64_t axis) {
  auto agree = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
  };
  for (int64_t d = 0; d < axis; ++d)
    if (!agree(data.getDimSize(d), output.getDimSize(d)))
      return false;
  return agree(indices.getDimSize(0), output.getDimSize(axis));
}

struct GatherOpLowering : public ConvertOpToLLVMPattern<GatherOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // A row window (see kGatherRowWindowAttr) takes a window of the innermost
    // columns of resident f16 rows into f32 rows of its width; anything else
    // is refused before any IR is built.
    auto window = op->getAttrOfType<DenseI64ArrayAttr>(kGatherRowWindowAttr);
    if (op->hasAttr(kGatherRowWindowAttr)) {
      auto windowData = dyn_cast<MemRefType>(op.getData().getType());
      auto windowOut = dyn_cast<MemRefType>(op.getOutput().getType());
      auto windowIdx = dyn_cast<MemRefType>(op.getIndices().getType());
      if (!window || window.size() != 2 || !windowData || !windowOut ||
          !windowIdx)
        return rewriter.notifyMatchFailure(op, "a malformed row window");
      const int64_t rank = windowData.getRank();
      const int64_t axis =
          op.getAxis() < 0 ? op.getAxis() + rank : op.getAxis();
      const int64_t width = rank > 0 ? windowData.getDimSize(rank - 1) : 0;
      const int64_t outWidth =
          windowOut.getRank() > 0
              ? windowOut.getDimSize(windowOut.getRank() - 1)
              : 0;
      auto getConst = op.getData().getDefiningOp<GetConstantOp>();
      if (rank < 2 || axis != rank - 2 || windowOut.getRank() != rank ||
          windowIdx.getRank() != 1 || !windowData.getElementType().isF16() ||
          !windowOut.getElementType().isF32() ||
          !(windowIdx.getElementType().isInteger(32) ||
            windowIdx.getElementType().isInteger(64)) ||
          window[0] < 0 || window[1] <= 0 ||
          (!ShapedType::isDynamic(width) &&
           (window[0] > width || window[1] > width - window[0])) ||
          (!ShapedType::isDynamic(outWidth) && outWidth != window[1]) ||
          !rowWindowOuterDimsMatch(windowData, windowIdx, windowOut, axis) ||
          (getConst && getConst->hasAttr("hip.disk_resident")))
        return rewriter.notifyMatchFailure(
            op, "a row window takes a window of the innermost columns of "
                "resident f16 rows into f32 rows");
    }

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    Value statePtr = adaptor.getCtx();
    std::optional<int64_t> diskConstantIndex;
    if (auto getConst = op.getData().getDefiningOp<GetConstantOp>();
        getConst && getConst->hasAttr("hip.disk_resident")) {
      llvm::APInt index;
      if (!matchPattern(getConst.getIndex(), m_ConstantInt(&index))) {
        return rewriter.notifyMatchFailure(
            op, "disk-resident constant index is not a constant");
      }
      diskConstantIndex = index.getSExtValue();
    }
    Value dataPtr =
        diskConstantIndex
            ? LLVM::ConstantOp::create(
                  rewriter, loc, i64Type,
                  rewriter.getI64IntegerAttr(*diskConstantIndex))
                  .getResult()
            : extractContiguousMemRefPtr(adaptor.getData(), rewriter, loc);
    Value indicesPtr =
        extractContiguousMemRefPtr(adaptor.getIndices(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    // Compute data_num_elements
    auto dataType = cast<MemRefType>(op.getData().getType());
    Value dataNumElementsVal =
        computeNumElements(dataType, adaptor.getData(), rewriter, loc);

    // Compute indices_num_elements
    auto indicesType = cast<MemRefType>(op.getIndices().getType());
    Value indicesNumElementsVal =
        computeNumElements(indicesType, adaptor.getIndices(), rewriter, loc);

    // Compute output_num_elements
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Value outputNumElementsVal =
        computeNumElements(outputType, adaptor.getOutput(), rewriter, loc);

    // element_size_bytes
    unsigned elementSizeBytes =
        dataType.getElementType().getIntOrFloatBitWidth() / 8;
    Value elemSizeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(elementSizeBytes));

    // axis attribute
    int64_t axisAttr = op.getAxis();
    int64_t dataRank = dataType.getRank();
    if (axisAttr < 0) {
      axisAttr += dataRank;
    }
    Value axisVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(axisAttr));

    // axis_size = data.shape[axis]; inner_size = product(data.shape[axis+1:]).
    Value axisSizeVal =
        getMemRefDimSize(dataType, static_cast<unsigned>(axisAttr),
                         adaptor.getData(), rewriter, loc);
    Value innerSizeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(1));
    for (int64_t d : llvm::seq<int64_t>(axisAttr + 1, dataRank)) {
      Value ds = getMemRefDimSize(dataType, static_cast<unsigned>(d),
                                  adaptor.getData(), rewriter, loc);
      innerSizeVal = LLVM::MulOp::create(rewriter, loc, innerSizeVal, ds);
    }

    // ONNX indices may be int32 or int64; pass the byte width so the runtime
    // kernel reads them with the correct stride (reading int32 as int64
    // otherwise fuses adjacent indices into out-of-range values).
    unsigned indicesElemBytes =
        indicesType.getElementType().getIntOrFloatBitWidth() / 8;
    Value indicesElemSizeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(indicesElemBytes));

    // Rows narrowed to a window of their innermost columns and widened, as
    // GgmlToHip's FuseGatherSliceCast left them (see kGatherRowWindowAttr).
    if (window) {
      auto i64 = [&](int64_t v) {
        return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                        rewriter.getI64IntegerAttr(v))
            .getResult();
      };
      Value outerSizeVal = i64(1);
      for (int64_t d : llvm::seq<int64_t>(0, axisAttr)) {
        Value ds = getMemRefDimSize(dataType, static_cast<unsigned>(d),
                                    adaptor.getData(), rewriter, loc);
        outerSizeVal = LLVM::MulOp::create(rewriter, loc, outerSizeVal, ds);
      }
      unsigned outputElemBytes =
          outputType.getElementType().getIntOrFloatBitWidth() / 8;
      SmallVector<Type, 13> windowParams = {
          ptrType, ptrType, ptrType, ptrType, i64Type, i64Type, i64Type,
          i64Type, i64Type, i64Type, i64Type, i64Type, i64Type};
      FailureOr<LLVM::LLVMFuncOp> windowFn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapGatherRowsWindow, windowParams, i32Type);
      if (failed(windowFn))
        return failure();
      // int wrap_gather_rows_window(RuntimeState*, void* data,
      //     void* indices, void* output, int64_t outer_size,
      //     int64_t axis_size, int64_t row_elems, int64_t col_offset,
      //     int64_t col_count, int64_t indices_num_elements,
      //     int64_t data_element_size_bytes,
      //     int64_t output_element_size_bytes,
      //     int64_t indices_element_size_bytes)
      SmallVector<Value> windowArgs = {statePtr,          dataPtr,
                                       indicesPtr,        outputPtr,
                                       outerSizeVal,      axisSizeVal,
                                       innerSizeVal,      i64(window[0]),
                                       i64(window[1]),    indicesNumElementsVal,
                                       elemSizeVal,       i64(outputElemBytes),
                                       indicesElemSizeVal};
      LLVM::CallOp::create(rewriter, loc, *windowFn, windowArgs);
      rewriter.eraseOp(op);
      return success();
    }

    // int wrap_gather(RuntimeState* state, void* data, void* indices,
    //                 void* output, int64_t axis, int64_t data_num_elements,
    //                 int64_t indices_num_elements,
    //                 int64_t output_num_elements,
    //                 int64_t axis_size, int64_t inner_size,
    //                 int64_t element_size_bytes,
    //                 int64_t indices_element_size_bytes)
    SmallVector<Type, 12> paramTypes = {ptrType, ptrType, ptrType, ptrType,
                                        i64Type, i64Type, i64Type, i64Type,
                                        i64Type, i64Type, i64Type, i64Type};
    if (diskConstantIndex) {
      paramTypes[1] = i64Type;
    }

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, diskConstantIndex ? kWrapGatherFromFile : kWrapGather,
        paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {statePtr,
                               dataPtr,
                               indicesPtr,
                               outputPtr,
                               axisVal,
                               dataNumElementsVal,
                               indicesNumElementsVal,
                               outputNumElementsVal,
                               axisSizeVal,
                               innerSizeVal,
                               elemSizeVal,
                               indicesElemSizeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateGatherLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.add<GatherOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
