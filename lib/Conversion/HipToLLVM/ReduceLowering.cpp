/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "mlir/IR/SymbolTable.h"

#include <optional>
#include <type_traits>

namespace mlir {
namespace hip {
namespace {

// The single axis stored in a constant axes memref, or failure when that
// memref is not a one-element constant. keepdims=0 deletes the axis, so
// matching input and output shapes from the trailing end is ambiguous when
// the deleted extent equals a surviving neighbor. By the time this pattern
// runs, the constant may still be a memref.global or already an
// llvm.mlir.global.
static FailureOr<int64_t> constantReducedAxis(Value axes, int64_t rank) {
  Value root = axes;
  while (auto castOp = root.getDefiningOp<memref::CastOp>())
    root = castOp.getSource();
  auto getGlobal = root.getDefiningOp<memref::GetGlobalOp>();
  if (!getGlobal)
    return failure();
  auto module = getGlobal->getParentOfType<ModuleOp>();
  if (!module)
    return failure();
  Operation *sym = SymbolTable::lookupSymbolIn(module, getGlobal.getNameAttr());
  if (!sym)
    return failure();
  Attribute init;
  if (auto global = dyn_cast<memref::GlobalOp>(sym))
    init = global.getInitialValueAttr();
  else if (auto global = dyn_cast<LLVM::GlobalOp>(sym)) {
    if (std::optional<Attribute> value = global.getValue())
      init = *value;
  }
  auto dense = dyn_cast_or_null<DenseIntElementsAttr>(init);
  if (!dense || dense.getNumElements() != 1)
    return failure();
  int64_t axis = (*dense.getValues<APInt>().begin()).getSExtValue();
  if (axis < 0)
    axis += rank;
  if (axis < 0 || axis >= rank)
    return failure();
  return axis;
}

// Generic template for reduction-style ops with the shared
//   (data, axes, output, keepdims, noop_with_empty_axes)
// signature, lowered to wrap_{op}.
//
// Handles: hip.reduce_sum, hip.reduce_mean, hip.reduce_max, hip.reduce_min,
// hip.reduce_prod.
//
// All three runtime functions share the exact same calling convention:
//   int wrap_reduce_*(RuntimeState* state, void* data, void* axes,
//                     void* output, int64_t data_num_elements,
//                     int64_t output_num_elements,
//                     int64_t axes_num_elements, int64_t data_type,
//                     int64_t keepdims, int64_t noop_with_empty_axes)
//
// Supports both static and dynamic shapes (computes num_elements at runtime).

// The single axis whose removal (keepdims=0) or collapse to 1 (keepdims=1)
// turns `in` into `out`, or -1 if none or more than one axis fits. A dynamic
// dim matches only a dynamic dim.
static int64_t inferSingleReducedAxis(ArrayRef<int64_t> in,
                                      ArrayRef<int64_t> out, bool keepdims) {
  const int64_t rank = static_cast<int64_t>(in.size());
  if (static_cast<int64_t>(out.size()) != (keepdims ? rank : rank - 1)) {
    return -1;
  }
  auto same = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) ? ShapedType::isDynamic(b) : a == b;
  };
  int64_t found = -1;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (in[axis] == 1) {
      continue;
    }
    bool fits = true;
    for (int64_t i = 0, o = 0; i < rank && fits; ++i) {
      if (i == axis) {
        if (keepdims) {
          fits = out[o++] == 1;
        }
        continue;
      }
      fits = same(in[i], out[o++]);
    }
    if (fits) {
      if (found >= 0) {
        return -1;
      }
      found = axis;
    }
  }
  return found;
}

template <typename OpTy>
struct ReduceOpLowering : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;
  const char *funcName;
  const char *opName;

  ReduceOpLowering(const LLVMTypeConverter &converter, const char *func,
                   const char *op)
      : ConvertOpToLLVMPattern<OpTy>(converter), funcName(func), opName(op) {}

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->template getParentOfType<ModuleOp>();
    Type ptrType = this->getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value dataPtr =
        extractContiguousMemRefPtr(adaptor.getData(), rewriter, loc);
    Value axesPtr =
        extractContiguousMemRefPtr(adaptor.getAxes(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto dataType = cast<MemRefType>(op.getData().getType());
    auto axesType = cast<MemRefType>(op.getAxes().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());

    int64_t dataTypeEnum = getHipdnnDataType(dataType.getElementType());
    if (dataTypeEnum < 0) {
      std::string msg = "unsupported element type for hip.";
      msg += opName;
      return rewriter.notifyMatchFailure(op, msg);
    }

    Value dataNumElements =
        computeNumElements(dataType, adaptor.getData(), rewriter, loc);
    Value outputNumElements =
        computeNumElements(outputType, adaptor.getOutput(), rewriter, loc);
    Value axesNumElements =
        computeNumElements(axesType, adaptor.getAxes(), rewriter, loc);

    Value dataTypeVal = createI64Const(dataTypeEnum);
    Value keepdimsVal = createI64Const(op.getKeepdims());
    Value noopWithEmptyAxesVal = createI64Const(op.getNoopWithEmptyAxes());

    // inner_size = product of the input dims after the last reduced axis. The
    // runtime kernel strides by it, so a non-trailing reduce (e.g. NCHW
    // channel-axis LayerNorm2d, axes=[1]) reads the right elements; it handles
    // one contiguous run of reduced axes.
    //
    // `reduced_axes` gives the axes directly. Without that attribute, a
    // one-element constant axes memref still names the axis. Shape inference
    // is only the fallback: the first trailing mismatch for static shapes,
    // inferSingleReducedAxis otherwise. Shapes alone cannot always identify
    // the axis (e.g. [1,6,5,5] -> [1,6,5] or [4,4,4] -> [4,4]).
    auto innerSizeAfter = [&](int64_t axis) -> Value {
      int64_t staticInner = 1;
      SmallVector<int64_t> dynamicDims;
      for (int64_t i = axis + 1; i < dataType.getRank(); ++i) {
        if (dataType.isDynamicDim(i)) {
          dynamicDims.push_back(i);
        } else {
          staticInner *= dataType.getDimSize(i);
        }
      }
      Value inner = createI64Const(staticInner);
      MemRefDescriptor desc(adaptor.getData());
      for (int64_t i : dynamicDims) {
        inner = LLVM::MulOp::create(rewriter, loc, inner,
                                    desc.size(rewriter, loc, i));
      }
      return inner;
    };

    Value innerSizeVal;
    if (std::optional<ArrayRef<int64_t>> axes = op.getReducedAxes()) {
      if (axes->empty()) {
        innerSizeVal = createI64Const(1);
      } else {
        if (axes->back() >= dataType.getRank()) {
          return rewriter.notifyMatchFailure(op, "reduced_axes out of range");
        }
        for (int64_t i = axes->front(); i < axes->back(); ++i) {
          if (!llvm::is_contained(*axes, i) && dataType.getDimSize(i) != 1) {
            return rewriter.notifyMatchFailure(
                op, "reduced_axes must be contiguous");
          }
        }
        innerSizeVal = innerSizeAfter(axes->back());
      }
    } else if (FailureOr<int64_t> axis =
                   constantReducedAxis(op.getAxes(), dataType.getRank());
               succeeded(axis)) {
      innerSizeVal = innerSizeAfter(*axis);
    } else if (dataType.hasStaticShape() && outputType.hasStaticShape()) {
      int64_t innerSize = 1;
      llvm::ArrayRef<int64_t> inShape = dataType.getShape();
      llvm::ArrayRef<int64_t> outShape = outputType.getShape();
      int64_t i = static_cast<int64_t>(inShape.size()) - 1;
      int64_t o = static_cast<int64_t>(outShape.size()) - 1;
      while (i >= 0 && o >= 0 && inShape[i] == outShape[o]) {
        innerSize *= inShape[i];
        --i;
        --o;
      }
      int64_t outNum = 1;
      for (int64_t d : outShape)
        outNum *= d;
      if (innerSize <= 0 || (outNum % innerSize) != 0)
        innerSize = 1;
      innerSizeVal = createI64Const(innerSize);
    } else {
      // inner_size = 1 is only right for a trailing reduce, so an axis the
      // shapes cannot pin down is rejected rather than guessed.
      int64_t axis = inferSingleReducedAxis(
          dataType.getShape(), outputType.getShape(), op.getKeepdims() != 0);
      if (axis < 0)
        return rewriter.notifyMatchFailure(
            op, "reduced axis is ambiguous: runtime axes and dynamic shapes "
                "do not identify a single axis");
      innerSizeVal = innerSizeAfter(axis);
    }

    SmallVector<Type, 11> paramTypes = {ptrType, ptrType, ptrType, ptrType,
                                        i64Type, i64Type, i64Type, i64Type,
                                        i64Type, i64Type, i64Type};

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, funcName, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 11> args = {statePtr,        dataPtr,
                                   axesPtr,         outputPtr,
                                   dataNumElements, outputNumElements,
                                   axesNumElements, dataTypeVal,
                                   keepdimsVal,     noopWithEmptyAxesVal,
                                   innerSizeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.mul_reduce_sum(%ctx) ins(%w, %x0, ...) outs(%out) {reduced_axes = [...]}
// hip.mul_reduce_sum_count(%ctx) ins(%w, %x) outs(%sum, %count) {...}
//   -> wrap_mul_reduce_sum(state, out, count_out, w, num_inputs, x_ptrs,
//                          x_widths, rank, x_shape, w_shape, first_axis,
//                          num_axes, data_type)
//
// x_ptrs and x_widths are host arrays: input i is viewed [outer, width_i]
// with width_i its last extent, and x_shape is the shape of the joined
// product (the last extent is the sum of the widths). w_shape is the shape of
// the weights; the runtime reads the broadcast off the two shapes. count_out
// is null for hip.mul_reduce_sum.
template <typename OpTy>
struct MulReduceSumOpLowering : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;
  static constexpr bool kCount = std::is_same_v<OpTy, MulReduceSumCountOp>;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type ptrType = this->getPtrType();
    Type i64Type = rewriter.getI64Type();
    auto i64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    // Stack array of i64 (or pointer) values for the host-side arguments.
    auto stackArray = [&](Type elemType, ArrayRef<Value> values) -> Value {
      Value array = LLVM::AllocaOp::create(
          rewriter, loc, ptrType,
          LLVM::LLVMArrayType::get(elemType, values.size()), i64Const(1),
          /*alignment=*/8);
      for (auto [i, v] : llvm::enumerate(values)) {
        Value gep = LLVM::GEPOp::create(rewriter, loc, ptrType, elemType, array,
                                        ArrayRef<LLVM::GEPArg>{(int32_t)i});
        LLVM::StoreOp::create(rewriter, loc, v, gep);
      }
      return array;
    };

    // The data operands, in the one form both ops share.
    SmallVector<Value> inputs, convertedInputs;
    Value output, convertedOutput, convertedCount;
    if constexpr (kCount) {
      inputs = {op.getInput()};
      convertedInputs = {adaptor.getInput()};
      output = op.getSumOutput();
      convertedOutput = adaptor.getSumOutput();
      convertedCount = adaptor.getCountOutput();
    } else {
      inputs.assign(op.getInputs().begin(), op.getInputs().end());
      convertedInputs.assign(adaptor.getInputs().begin(),
                             adaptor.getInputs().end());
      output = op.getOutput();
      convertedOutput = adaptor.getOutput();
    }

    auto outputType = cast<MemRefType>(output.getType());
    if (!outputType.getElementType().isF16() &&
        !outputType.getElementType().isF32())
      return rewriter.notifyMatchFailure(op, "mul_reduce_sum supports f16/f32");
    int64_t dataType = getHipdnnDataType(outputType.getElementType());

    auto firstType = cast<MemRefType>(inputs.front().getType());
    const int64_t rank = firstType.getRank();
    SmallVector<Value> srcPtrs, widths, xShape, wShape;
    for (auto [input, converted] : llvm::zip_equal(inputs, convertedInputs)) {
      auto inputType = cast<MemRefType>(input.getType());
      srcPtrs.push_back(extractContiguousMemRefPtr(converted, rewriter, loc));
      widths.push_back(
          getMemRefDimSize(inputType, rank - 1, converted, rewriter, loc));
    }
    for (int64_t d : llvm::seq<int64_t>(rank - 1))
      xShape.push_back(getMemRefDimSize(firstType, d, convertedInputs.front(),
                                        rewriter, loc));
    Value lastExtent = i64Const(0);
    for (Value w : widths)
      lastExtent = LLVM::AddOp::create(rewriter, loc, lastExtent, w);
    xShape.push_back(lastExtent);
    auto weightsType = cast<MemRefType>(op.getWeights().getType());
    for (int64_t d : llvm::seq<int64_t>(rank))
      wShape.push_back(getMemRefDimSize(weightsType, d, adaptor.getWeights(),
                                        rewriter, loc));

    ArrayRef<int64_t> axes = op.getReducedAxes();
    SmallVector<Type, 13> paramTypes = {
        ptrType, ptrType, ptrType, ptrType, i64Type, ptrType, ptrType,
        i64Type, ptrType, ptrType, i64Type, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, op->template getParentOfType<ModuleOp>(), kWrapMulReduceSum,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    SmallVector<Value, 13> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(convertedOutput, rewriter, loc),
        extractOptionalMemRefPtr(convertedCount, rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getWeights(), rewriter, loc),
        i64Const(srcPtrs.size()),
        stackArray(ptrType, srcPtrs),
        stackArray(i64Type, widths),
        i64Const(rank),
        stackArray(i64Type, xShape),
        stackArray(i64Type, wShape),
        i64Const(axes.front()),
        i64Const(axes.size()),
        i64Const(dataType)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateReduceLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.insert<ReduceOpLowering<ReduceSumOp>>(converter, kWrapReduceSum,
                                                 "reduce_sum");
  patterns.insert<MulReduceSumOpLowering<MulReduceSumOp>,
                  MulReduceSumOpLowering<MulReduceSumCountOp>>(converter);
  patterns.insert<ReduceOpLowering<ReduceMeanOp>>(converter, kWrapReduceMean,
                                                  "reduce_mean");
  patterns.insert<ReduceOpLowering<ReduceL2Op>>(converter, kWrapReduceL2,
                                                "reduce_l2");
  patterns.insert<ReduceOpLowering<ReduceMaxOp>>(converter, kWrapReduceMax,
                                                 "reduce_max");
  patterns.insert<ReduceOpLowering<ReduceMinOp>>(converter, kWrapReduceMin,
                                                 "reduce_min");
  patterns.insert<ReduceOpLowering<ReduceProdOp>>(converter, kWrapReduceProd,
                                                  "reduce_prod");
}

} // namespace hip
} // namespace mlir
