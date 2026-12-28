/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APInt.h"

#include <limits>

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// Slice lowering
//===----------------------------------------------------------------------===//
//
// Two patterns are registered (in benefit order):
//
//   * SliceDecompose (benefit=2) — when starts/ends/axes/steps are all
//     compile-time constants, the op is rewritten to a `tensor.extract_slice`,
//     which bufferizes to a zero-copy `memref.subview`. A negative step on a
//     static axis becomes the positive-step view of the same elements plus a
//     `hip.reverse`, one strided-copy launch with no host synchronization.
//     The positive-step case is the by-far most common case in
//     transformer models (slicing a fixed prefix off a static-shape KV / mask
//     tensor) and avoids any runtime call. A dim not touched by `axes`
//     forwards through `tensor.dim`. A sliced static dim applies the ONNX
//     clamping rules at compile time; a sliced dynamic dim with a positive
//     step applies them with index arithmetic on `tensor.dim`.
//
//   * SliceToHip (benefit=1) — fallback for non-constant indices, a negative
//     step on a dynamic axis, or a constant slice SliceDecompose declines.
//     When the parameters still resolve against a static input and result
//     (resolveStaticSlice), they are recorded on the op as
//     `static_starts`/`static_steps` and `wrap_slice_static` runs without a
//     readback. Produces a native `hip.slice` DPS op, executed by `wrap_slice`
//     in
//     Runtime/real/slice.cpp since #284 (this comment claimed a throwing stub
//     long after that landed). Worth knowing when reading the extent logic
//     below: that runtime D2Hs starts/ends/axes/steps and synchronizes the
//     stream on every call, so this op already costs a host sync per
//     execution. Dynamic output dims are computed from
//     the slice bounds when those are host-resolvable, and otherwise fall back
//     to `tensor.dim` on `data` (an upper bound — Slice cannot widen any axis).
//
// That fallback is only an upper bound, and an upper bound is not a safe
// stand-in for the extent: the extent this pattern puts on the `tensor.empty`
// init IS the output shape as far as everything downstream is concerned, since
// `tensor.dim` of a DPS result resolves through to the init. A Slice that keeps
// one row of a 12k-row tensor therefore hands every consumer a 12k-row shape.
// Gemma-4 26B-A4B decode does exactly this — `Slice(CumSum(attention_mask),
// Shape(attn)[1] - Shape(ids)[1], Shape(attn)[1])` takes the single current
// query position — and the inflated extent turned the causal mask from
// [1, 1, S] into [1, S, S], 60% of a decode step. Hence resolveHostIndex:
// `ends - starts` is host arithmetic over `onnx.Shape` entries, so the true
// extent is computable without any device readback.
//
// The one extent that must NOT shrink is zero, and only when this result is
// the allocation a loop appends into. FixLoopAccumulatorOffset.cpp rewrites a
// growing-Concat accumulator in an outlined `hip.loop` body and, as its header
// states, "assumes ... v_init is pre-sized to full capacity (the canonical
// `Slice(x, k, k, axis) -> Loop` pattern)". A zero-capacity init leaves the
// loop appending chunks into nothing -- on Qwen3.6-VL's windowed attention
// that surfaced as `memrefCopy(rank-2 strided) failed: invalid pitch argument`,
// because the append subview's destination pitch was 0. A ranked result is
// that allocation, so a zero length falls back to the data dim; see
// buildAllocCapacity. An unranked result is never a seed: `hip.loop` requires
// a ranked v_init, and loop outlining runs before this conversion. Consumers
// have no other shape for it, so it always gets its exact length.

/// Return the dense-elements attribute backing \p value if it can be
/// determined at compile time. Recognizes arith constants, inspectable
/// hip.constant value carriers produced before `convertComputeOps`, and a
/// legacy initialized-global bridge.
static mlir::DenseElementsAttr getCompileTimeConstantTensor(mlir::Value value) {
  mlir::Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return nullptr;
  if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(defOp))
    return mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  if (auto attr = defOp->getAttr("value"))
    if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(attr))
      return dense;
  if (auto toTensor = mlir::dyn_cast<mlir::bufferization::ToTensorOp>(defOp)) {
    auto bufDef =
        toTensor.getBuffer().getDefiningOp<mlir::memref::GetGlobalOp>();
    if (!bufDef)
      return nullptr;
    auto module = bufDef->getParentOfType<mlir::ModuleOp>();
    if (!module)
      return nullptr;
    auto global =
        module.lookupSymbol<mlir::memref::GlobalOp>(bufDef.getNameAttr());
    if (!global)
      return nullptr;
    return mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        global.getInitialValueAttr());
  }
  return nullptr;
}

/// Populate \p out from a dense 1-D integer tensor attribute.
static mlir::LogicalResult
denseIntVectorToSmallVector(mlir::DenseElementsAttr dense,
                            llvm::SmallVectorImpl<int64_t> &out) {
  if (!dense)
    return mlir::failure();
  auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(dense.getType());
  if (!tensorType || tensorType.getRank() != 1)
    return mlir::failure();
  auto elemTy = tensorType.getElementType();
  if (!elemTy.isInteger(64) && !elemTy.isInteger(32))
    return mlir::failure();
  out.clear();
  for (mlir::APInt entry : dense.getValues<mlir::APInt>())
    out.push_back(entry.getSExtValue());
  return mlir::success();
}

/// Extract a 1-D integer tensor constant into a SmallVector<int64_t>.
/// Returns failure if the tensor is missing, not 1-D, or not int32/int64.
static mlir::LogicalResult
extractIntVector(mlir::Value v, llvm::SmallVectorImpl<int64_t> &out) {
  if (!v)
    return mlir::failure();
  return denseIntVectorToSmallVector(getCompileTimeConstantTensor(v), out);
}

/// Prefer compile-time slice params stamped by SliceShapeFold while producers
/// were generic ONNX constants; fall back to inspecting inline carriers.
static mlir::LogicalResult
extractSliceParamVector(mlir::Operation *op, llvm::StringRef attrName,
                        mlir::Value operand,
                        llvm::SmallVectorImpl<int64_t> &out) {
  if (auto attr = op->getAttrOfType<mlir::DenseI64ArrayAttr>(attrName)) {
    out.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
    return mlir::success();
  }
  return extractIntVector(operand, out);
}

/// Normalise an ONNX Slice operand reference (`v`): if it is an `onnx.NoValue`
/// placeholder (used for absent optional inputs), returns null Value.
static mlir::Value normaliseOptional(mlir::Value v) {
  if (!v)
    return v;
  auto defOp = v.getDefiningOp();
  if (defOp && defOp->getName().getStringRef() == "onnx.NoValue")
    return mlir::Value();
  return v;
}

/// Producer-chain depth walked by `resolveHostIndex`. Shape arithmetic in
/// exported graphs is a handful of ops deep; the bound only stops a
/// pathological walk.
static constexpr int kHostIndexMaxDepth = 8;

/// \p x (an `index`) as an element of the integer type \p elemTy holds it:
/// truncated to that width, then sign-extended back. Shape arithmetic is
/// rebuilt at index width, but the graph evaluates it at the element width,
/// so an i32 `n * n + 3` wraps there and must wrap here too.
static mlir::Value wrapToElementWidth(mlir::OpBuilder &b, mlir::Location loc,
                                      mlir::Value x, mlir::Type elemTy) {
  unsigned width = elemTy.getIntOrFloatBitWidth();
  if (width >= 64)
    return x;
  mlir::Value narrow =
      mlir::arith::IndexCastOp::create(b, loc, b.getIntegerType(width), x);
  return mlir::arith::IndexCastOp::create(b, loc, b.getIndexType(), narrow);
}

/// Resolve element \p idx of an integer shape tensor \p v to a host `index`
/// SSA value, materializing `arith` ops as needed. Returns a null Value when
/// the element is not host-computable.
///
/// Both the pre- and post-conversion spelling of ONNX shape arithmetic are
/// accepted, because the greedy driver gives no ordering guarantee between this
/// pattern and the ones rewriting the producers: `onnx.Shape` may still be
/// present, or may already be
/// `tensor.from_elements(arith.index_cast(tensor.dim))`, and `onnx.Sub` may
/// already be `hip.sub`. On Gemma-4 26B-A4B it is in practice the ONNX
/// spelling that arrives here, this pattern running first; the post-conversion
/// spelling is covered by test 10 in test_slice.mlir rather than by a model,
/// since nothing pins the order and losing either branch silently costs the
/// extent.
static mlir::Value resolveHostIndex(mlir::OpBuilder &b, mlir::Location loc,
                                    mlir::Value v, int64_t idx, int depth) {
  if (!v || idx < 0 || depth > kHostIndexMaxDepth)
    return {};
  auto vType = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!vType || !vType.getElementType().isSignlessInteger())
    return {};
  // Bound the request against the value's own extent once, here, rather than in
  // each producer branch: an out-of-range element must fail rather than resolve
  // to something plausible. Without this an `onnx.Shape` narrowed by its `end`
  // attribute would hand back dim(start + idx) for an element it does not have,
  // which is the same class of silently-wrong extent this file exists to fix.
  if (vType.hasStaticShape() && idx >= vType.getNumElements())
    return {};

  if (mlir::DenseElementsAttr dense = getCompileTimeConstantTensor(v)) {
    if (idx >= dense.getNumElements())
      return {};
    return mlir::arith::ConstantIndexOp::create(
        b, loc,
        (*(dense.getValues<mlir::APInt>().begin() + idx)).getSExtValue());
  }

  mlir::Operation *def = v.getDefiningOp();
  if (!def)
    return {};

  if (auto fromElems = mlir::dyn_cast<mlir::tensor::FromElementsOp>(def)) {
    if (idx >= static_cast<int64_t>(fromElems.getElements().size()))
      return {};
    mlir::Value elem = fromElems.getElements()[idx];
    // ShapeToTensorDims index_casts every tensor.dim to i64 to pack it; take
    // the index back rather than casting a second time. A narrower cast
    // truncates, so it stays.
    if (auto cast = elem.getDefiningOp<mlir::arith::IndexCastOp>())
      if (cast.getIn().getType().isIndex() &&
          vType.getElementType().getIntOrFloatBitWidth() >= 64)
        return cast.getIn();
    return mlir::arith::IndexCastOp::create(b, loc, b.getIndexType(), elem);
  }

  if (auto cast = mlir::dyn_cast<mlir::tensor::CastOp>(def))
    return resolveHostIndex(b, loc, cast.getSource(), idx, depth + 1);

  llvm::StringRef opName = def->getName().getStringRef();

  // Reshape-like ops keep row-major element order, so element idx of the
  // result is element idx of the source. Exporters wrap scalar shape
  // arithmetic in Unsqueeze to build 1-D Slice bounds -- Whisper's
  // `Slice(embed_positions, Unsqueeze(past_len), Unsqueeze(past_len + len))`
  // -- which converts to `tensor.expand_shape`.
  if (mlir::isa<mlir::tensor::ExpandShapeOp, mlir::tensor::CollapseShapeOp,
                mlir::tensor::ReshapeOp>(def) ||
      opName == "onnx.Unsqueeze" || opName == "onnx.Squeeze" ||
      opName == "onnx.Reshape" || opName == "onnx.Flatten")
    return resolveHostIndex(b, loc, def->getOperand(0), idx, depth + 1);

  // `Gather(Shape(x), k)` on the 1-D shape vector with compile-time indices:
  // element idx is element indices[idx] of the data. GatherToHip may run
  // first, so the converted hip.gather(ctx, data, indices, init) is matched
  // too.
  auto hipGather = mlir::dyn_cast<mlir::hip::GatherOp>(def);
  if (opName == "onnx.Gather" || hipGather) {
    mlir::Value data = hipGather ? hipGather.getData() : def->getOperand(0);
    mlir::Value indicesVal =
        hipGather ? hipGather.getIndices() : def->getOperand(1);
    auto dataType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
    if (!dataType || dataType.getRank() != 1 || !dataType.hasStaticShape())
      return {};
    if (auto axisAttr = def->getAttrOfType<mlir::IntegerAttr>("axis")) {
      int64_t axis = axisAttr.getValue().getSExtValue();
      if (axis != 0 && axis != -1)
        return {};
    }
    mlir::DenseElementsAttr indices = getCompileTimeConstantTensor(indicesVal);
    if (!indices || idx >= indices.getNumElements())
      return {};
    int64_t k =
        (*(indices.getValues<mlir::APInt>().begin() + idx)).getSExtValue();
    if (k < 0)
      k += dataType.getDimSize(0);
    if (k < 0 || k >= dataType.getDimSize(0))
      return {};
    return resolveHostIndex(b, loc, data, k, depth + 1);
  }

  // Unconverted onnx.Shape: element idx is dim (start + idx) of the operand.
  // `start` is normalized as ShapeToTensorDims normalizes it; `end` only bounds
  // how many elements exist, which the caller-side extent check above covers.
  if (opName == "onnx.Shape") {
    mlir::Value input = def->getOperand(0);
    auto inType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!inType)
      return {};
    int64_t rank = inType.getRank();
    int64_t start = 0;
    if (auto startAttr = def->getAttrOfType<mlir::IntegerAttr>("start"))
      start = startAttr.getSInt();
    if (start < 0)
      start += rank;
    start = std::max(start, int64_t(0));
    int64_t dimIdx = start + idx;
    if (dimIdx < 0 || dimIdx >= rank)
      return {};
    if (!inType.isDynamicDim(dimIdx))
      return mlir::arith::ConstantIndexOp::create(b, loc,
                                                  inType.getDimSize(dimIdx));
    return mlir::tensor::DimOp::create(b, loc, input, dimIdx);
  }

  bool isHipNeg = mlir::isa<mlir::hip::NegOp>(def);
  if (isHipNeg || opName == "onnx.Neg") {
    mlir::Value x = resolveHostIndex(b, loc, def->getOperand(isHipNeg ? 1 : 0),
                                     idx, depth + 1);
    if (!x) {
      return {};
    }
    return wrapToElementWidth(
        b, loc,
        mlir::arith::SubIOp::create(
            b, loc, mlir::arith::ConstantIndexOp::create(b, loc, 0), x),
        vType.getElementType());
  }

  // Binary shape arithmetic. hip elementwise ops are DPS, so their operands are
  // (ctx, lhs, rhs, out); the ONNX forms are plain (lhs, rhs).
  unsigned lhsPos = 0;
  bool isHip = mlir::isa<mlir::hip::SubOp, mlir::hip::AddOp, mlir::hip::MulOp,
                         mlir::hip::DivOp>(def);
  if (isHip)
    lhsPos = 1;
  else if (opName != "onnx.Sub" && opName != "onnx.Add" &&
           opName != "onnx.Mul" && opName != "onnx.Div")
    return {};

  mlir::Value lhs = def->getOperand(lhsPos);
  mlir::Value rhs = def->getOperand(lhsPos + 1);
  // Flat indexing is valid only for scalars or statically identical shapes.
  // Other broadcast layouts need coordinate mapping; leave them to readback.
  auto elemIdx = [&](mlir::Value operand) -> std::optional<int64_t> {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
    if (!t || !t.hasStaticShape())
      return std::nullopt;
    if (t.getNumElements() == 1)
      return 0;
    if (vType.hasStaticShape() && t.getShape() == vType.getShape())
      return idx;
    return std::nullopt;
  };
  auto lhsIdx = elemIdx(lhs);
  auto rhsIdx = elemIdx(rhs);
  if (!lhsIdx || !rhsIdx)
    return {};
  mlir::Value l = resolveHostIndex(b, loc, lhs, *lhsIdx, depth + 1);
  mlir::Value r = resolveHostIndex(b, loc, rhs, *rhsIdx, depth + 1);
  if (!l || !r)
    return {};

  bool isSub = isHip ? mlir::isa<mlir::hip::SubOp>(def) : opName == "onnx.Sub";
  bool isAdd = isHip ? mlir::isa<mlir::hip::AddOp>(def) : opName == "onnx.Add";
  bool isDiv = isHip ? mlir::isa<mlir::hip::DivOp>(def) : opName == "onnx.Div";
  mlir::Type elemTy = vType.getElementType();
  if (isSub)
    return wrapToElementWidth(b, loc, mlir::arith::SubIOp::create(b, loc, l, r),
                              elemTy);
  if (isAdd)
    return wrapToElementWidth(b, loc, mlir::arith::AddIOp::create(b, loc, l, r),
                              elemTy);
  if (isDiv) {
    // ONNX integer Div truncates toward zero, matching arith.divsi. A divisor
    // that is not a non-zero compile-time constant could fault on the host,
    // so leave that bound unresolved.
    std::optional<int64_t> divisor = mlir::getConstantIntValue(r);
    if (!divisor || *divisor == 0)
      return {};
    return wrapToElementWidth(
        b, loc, mlir::arith::DivSIOp::create(b, loc, l, r), elemTy);
  }
  return wrapToElementWidth(b, loc, mlir::arith::MulIOp::create(b, loc, l, r),
                            elemTy);
}

/// A runtime Slice bound \p v on an axis of extent \p dim, resolved for a
/// positive step: a negative bound counts from the end, then the result is
/// clamped to [0, dim]. The sign is not known until run time, so both forms
/// are computed and selected between. Neither sentinel exporters use needs
/// special handling: INT64_MAX ("to the end") stays positive, so `v + dim`
/// overflows but is never selected, and the clamp returns `dim`; INT64_MIN
/// ("from the beginning") cannot overflow, since adding a non-negative `dim`
/// only moves it toward zero.
static mlir::Value normalizeSliceBound(mlir::OpBuilder &b, mlir::Location loc,
                                       mlir::Value v, mlir::Value dim) {
  mlir::Value zero = mlir::arith::ConstantIndexOp::create(b, loc, 0);
  mlir::Value shifted = mlir::arith::AddIOp::create(b, loc, v, dim);
  mlir::Value isNeg = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::slt, v, zero);
  mlir::Value picked = mlir::arith::SelectOp::create(b, loc, isNeg, shifted, v);
  picked = mlir::arith::MaxSIOp::create(b, loc, picked, zero);
  return mlir::arith::MinSIOp::create(b, loc, picked, dim);
}

/// Emit the number of elements ONNX Slice produces on one axis, given runtime
/// `start`/`end` bounds and a positive compile-time \p step. Mirrors the
/// compile-time arithmetic in SliceDecompose; `arith` ops are needed here only
/// because the bounds are not known until run time.
static mlir::Value buildSliceExtent(mlir::OpBuilder &b, mlir::Location loc,
                                    mlir::Value dim, mlir::Value start,
                                    mlir::Value end, int64_t step) {
  mlir::Value zero = mlir::arith::ConstantIndexOp::create(b, loc, 0);
  mlir::Value lo = normalizeSliceBound(b, loc, start, dim);
  mlir::Value hi = normalizeSliceBound(b, loc, end, dim);
  mlir::Value len = mlir::arith::SubIOp::create(b, loc, hi, lo);
  len = mlir::arith::MaxSIOp::create(b, loc, len, zero);
  if (step == 1)
    return len;
  return mlir::arith::CeilDivSIOp::create(
      b, loc, len, mlir::arith::ConstantIndexOp::create(b, loc, step));
}

/// Capacity to put on the `tensor.empty` init for a slice length \p len: the
/// length itself, or \p dim when the length is zero. A zero-length init is a
/// zero-byte buffer, and the `Slice(x, k, k, axis) -> Loop` accumulator seed
/// (see the file header) needs full capacity to append into. The compare is
/// against a run-time value because a bound pair can be equal only at run time;
/// bounds that are never equal are unaffected, so Gemma-4 -- whose length is
/// `Shape(attn)[1] - Shape(ids)[1]`, 1 at decode and S at prefill -- still gets
/// its exact extent.
static mlir::Value buildAllocCapacity(mlir::OpBuilder &b, mlir::Location loc,
                                      mlir::Value dim, mlir::Value len) {
  mlir::Value zero = mlir::arith::ConstantIndexOp::create(b, loc, 0);
  mlir::Value isEmpty = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::eq, len, zero);
  return mlir::arith::SelectOp::create(b, loc, isEmpty, dim, len);
}

/// Result type of an ONNX Slice. The importer leaves it unranked
/// (`tensor<*xT>`) when it could not infer the shape, as in a TF
/// `tf.slice(begin, size)` export inside a loop body. Slice never changes the
/// rank. An axis it does not slice keeps the data dim, and a sliced axis is
/// dynamic. When \p axes is null every axis may be sliced.
///
/// Nothing downstream checks an inferred dynamic extent against the slice, so
/// a caller must give each sliced axis its exact length: SliceDecompose takes
/// the static sizes it computed, and SliceToHip reads unresolved bounds back.
static mlir::RankedTensorType
inferSliceResultType(mlir::Operation *op, mlir::RankedTensorType dataType,
                     const llvm::SmallVectorImpl<int64_t> *axes) {
  if (auto ranked =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType()))
    return ranked;
  int64_t rank = dataType.getRank();
  llvm::SmallVector<int64_t> shape(rank, mlir::ShapedType::kDynamic);
  if (axes) {
    llvm::SmallVector<bool> sliced(rank, false);
    for (int64_t a : *axes) {
      int64_t axis = a < 0 ? a + rank : a;
      if (axis >= 0 && axis < rank)
        sliced[axis] = true;
    }
    for (int64_t i = 0; i < rank; ++i)
      if (!sliced[i])
        shape[i] = dataType.getDimSize(i);
  }
  return mlir::RankedTensorType::get(shape, dataType.getElementType());
}

struct SliceDecompose : public mlir::RewritePattern {
  SliceDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Slice", /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() < 3 || op->getNumOperands() > 5 ||
        op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected 3-5 inputs, 1 output");

    mlir::Value data = op->getOperand(0);
    auto dataType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
    if (!dataType)
      return rewriter.notifyMatchFailure(op, "expected ranked data");

    int64_t rank = dataType.getRank();

    llvm::SmallVector<int64_t> startsVec, endsVec;
    if (mlir::failed(extractSliceParamVector(op, "hipdnn.slice_starts",
                                             op->getOperand(1), startsVec)) ||
        mlir::failed(extractSliceParamVector(op, "hipdnn.slice_ends",
                                             op->getOperand(2), endsVec)))
      return rewriter.notifyMatchFailure(
          op, "starts/ends are not compile-time constants");

    llvm::SmallVector<int64_t> axesVec;
    if (op->getNumOperands() >= 4) {
      mlir::Value axes = normaliseOptional(op->getOperand(3));
      if (axes) {
        if (mlir::failed(extractSliceParamVector(op, "hipdnn.slice_axes", axes,
                                                 axesVec)))
          return rewriter.notifyMatchFailure(
              op, "axes is not a compile-time constant");
      } else if (auto attr = op->getAttrOfType<mlir::DenseI64ArrayAttr>(
                     "hipdnn.slice_axes")) {
        axesVec.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
      }
    }
    // ONNX: omitted axes are the leading len(starts) axes, not every axis.
    if (axesVec.empty())
      for (int64_t i : llvm::seq<int64_t>(startsVec.size()))
        axesVec.push_back(i);

    llvm::SmallVector<int64_t> stepsVec;
    if (op->getNumOperands() == 5) {
      mlir::Value steps = normaliseOptional(op->getOperand(4));
      if (steps) {
        if (mlir::failed(extractSliceParamVector(op, "hipdnn.slice_steps",
                                                 steps, stepsVec)))
          return rewriter.notifyMatchFailure(
              op, "steps is not a compile-time constant");
      } else if (auto attr = op->getAttrOfType<mlir::DenseI64ArrayAttr>(
                     "hipdnn.slice_steps")) {
        stepsVec.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
      }
    }
    if (stepsVec.empty())
      stepsVec.assign(axesVec.size(), 1);

    mlir::RankedTensorType outType =
        inferSliceResultType(op, dataType, &axesVec);

    if (axesVec.size() != startsVec.size() ||
        axesVec.size() != endsVec.size() || axesVec.size() != stepsVec.size())
      return rewriter.notifyMatchFailure(op, "starts/ends/axes/steps mismatch");

    // tensor.extract_slice only supports positive strides. A negative step
    // selects the same elements as a positive-step view in reverse order, so
    // it becomes that view followed by hip.reverse (see below).
    for (int64_t s : stepsVec)
      if (s == 0)
        return rewriter.notifyMatchFailure(op, "zero step");

    mlir::Location loc = op->getLoc();

    // Build the set of axes touched by slice and validate each one: a static
    // axis applies the ONNX clamping rules at compile time, a dynamic one
    // only takes the forms its run-time clamp below supports.
    llvm::SmallSet<int64_t, 8> seenAxes;
    for (size_t k = 0; k < axesVec.size(); ++k) {
      int64_t axis = axesVec[k];
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank)
        return rewriter.notifyMatchFailure(op, "axis out of range");
      if (!seenAxes.insert(axis).second)
        return rewriter.notifyMatchFailure(op, "duplicate axis");
      // ONNX clamps start/end against `dim`. On a dynamic axis the clamp of
      // a positive step is a few index ops on `tensor.dim` (see below); a
      // negative step would also need a reversed view of run-time length,
      // so it falls through to the hip.slice runtime op.
      if (!dataType.isDynamicDim(axis))
        continue;
      if (stepsVec[k] < 0)
        return rewriter.notifyMatchFailure(
            op, "negative step on a dynamic input dim");
      // A slice that is empty for every dim, such as Slice(x, k, k, axis),
      // may seed a loop accumulator, whose allocation must keep full
      // capacity (see the file header); hip.slice keeps it.
      const int64_t start = startsVec[k], end = endsVec[k];
      if ((start >= 0) == (end >= 0) && start >= end)
        return rewriter.notifyMatchFailure(
            op, "always-empty slice of a dynamic input dim");
      // The stride of a run-time extent stays static, so a step that could
      // overflow the bufferized view's strides is left to hip.slice unless
      // the result is known to hold at most one element (stride 1 then).
      const bool atMostOne =
          !outType.isDynamicDim(axis) && outType.getDimSize(axis) <= 1;
      if (!atMostOne && stepsVec[k] > std::numeric_limits<int32_t>::max())
        return rewriter.notifyMatchFailure(op,
                                           "huge step on a dynamic input dim");
    }

    // Default: full range, unit stride on every dim. A static dim's size is an
    // attr; a dynamic one stays empty until every check below has passed and
    // then takes its `tensor.dim` (the run-time clamp for a sliced axis).
    llvm::SmallVector<mlir::OpFoldResult> offsets, sizes, strides;
    offsets.assign(rank, rewriter.getIndexAttr(0));
    sizes.assign(rank, mlir::OpFoldResult());
    strides.assign(rank, rewriter.getIndexAttr(1));
    for (int64_t i : llvm::seq<int64_t>(rank))
      if (!dataType.isDynamicDim(i))
        sizes[i] = rewriter.getIndexAttr(dataType.getDimSize(i));

    // Apply per-axis (start, end, step), implementing the ONNX spec's
    // negative-index and clamping rules.
    //
    // extract_slice rejects offset >= dim even when the slice size is 0
    // (`offset 0 is out-of-bounds: <offset> >= <dim>` — the leading 0 is the
    // dimension index). ONNX Slice(x, dim, dim) and Slice(x, dim, INT64_MAX)
    // are empty and clamp start to dim, so a length-3 shape sliced from index
    // 3 would be extract_slice [3][0] and fail verification. A size-0 view
    // holds no elements, so any in-range offset is the same tensor; use 0
    // when dim > 0. A source dim of 0 has no in-range offset, so that result
    // is tensor.empty rather than extract_slice. This does not apply to the
    // hip.slice path: a runtime-zero extent there stays full capacity so a
    // loop accumulator can append into it.
    //
    // A negative step walks start, start + step, ... downwards. The same
    // elements, lowest first, are the positive-step view starting at the last
    // one with stride -step; reversing that view along the axis gives the
    // slice. For data of length 6:
    //
    //   Slice(x, starts=[-1], ends=[-INT64_MAX], steps=[-2])  -> x[5], x[3],
    //   x[1] view = extract_slice x[1] [3] [2]                     -> x[1],
    //   x[3], x[5] hip.reverse(view) {axes = [0]}                        ->
    //   x[5], x[3], x[1]
    // An input with a zero-sized dimension has no elements, so every slice of
    // it is empty, including when the zero-sized axis is not sliced.
    bool noInBoundsView = llvm::is_contained(dataType.getShape(), 0);
    llvm::SmallVector<int64_t> reversedAxes;
    // Dynamic axes get their bounds after the checks below, so a match
    // failure leaves the IR untouched.
    llvm::SmallVector<size_t> dynamicAxisSlots;
    for (size_t k = 0; k < axesVec.size(); ++k) {
      int64_t axis = axesVec[k];
      if (axis < 0)
        axis += rank;

      if (dataType.isDynamicDim(axis)) {
        dynamicAxisSlots.push_back(k);
        if (!outType.isDynamicDim(axis))
          sizes[axis] = rewriter.getIndexAttr(outType.getDimSize(axis));
        continue;
      }

      int64_t dim = dataType.getDimSize(axis);
      int64_t start = startsVec[k];
      int64_t end = endsVec[k];
      int64_t step = stepsVec[k];

      if (start < 0)
        start += dim;
      if (end < 0)
        end += dim;
      // The span is at most dim, so 1 + (span - 1) / step cannot overflow
      // the way a ceiling division with a near-INT64 step would. Negating
      // INT64_MIN overflows too; any step at least as wide as the span
      // selects only the first element, so INT64_MAX stands in for it.
      auto magnitude = [](int64_t negativeStep) {
        return negativeStep == std::numeric_limits<int64_t>::min()
                   ? std::numeric_limits<int64_t>::max()
                   : -negativeStep;
      };
      int64_t size;
      if (step > 0) {
        // Positive-step clamp per spec: start in [0, dim], end in [0, dim].
        start = std::clamp<int64_t>(start, 0, dim);
        end = std::clamp<int64_t>(end, 0, dim);
        size = end > start ? 1 + (end - start - 1) / step : 0;
      } else if (dim == 0) {
        size = 0;
      } else {
        // Negative-step clamp per spec: start in [0, dim-1], end in [-1,
        // dim-1].
        start = std::clamp<int64_t>(start, 0, dim - 1);
        end = std::clamp<int64_t>(end, -1, dim - 1);
        step = magnitude(step);
        size = start > end ? 1 + (start - end - 1) / step : 0;
        if (size > 0)
          start -= (size - 1) * step;
        if (size > 1)
          reversedAxes.push_back(axis);
      }
      if (size < 0)
        size = 0;
      if (size == 0) {
        if (dim == 0)
          noInBoundsView = true;
        else
          start = 0;
      }
      // The stride of an axis with at most one element selects nothing, and
      // a huge one would overflow the strides of the bufferized view.
      if (size <= 1)
        step = 1;

      offsets[axis] = rewriter.getIndexAttr(start);
      sizes[axis] = rewriter.getIndexAttr(size);
      strides[axis] = rewriter.getIndexAttr(step);
    }

    // extract_slice must declare exactly the shape its sizes imply: a `?`
    // over a static size fails verification. Build the view, reverse, and
    // empty result with that shape, and cast back to a more dynamic declared
    // result (`tensor<?xf32>` for a static flip) at the end. An unranked
    // result has no declared shape and takes this one.
    llvm::SmallVector<int64_t> sliceShape;
    for (mlir::OpFoldResult size : sizes) {
      std::optional<int64_t> c =
          size ? mlir::getConstantIntValue(size) : std::nullopt;
      sliceShape.push_back(c ? *c : mlir::ShapedType::kDynamic);
    }
    auto sliceType =
        mlir::RankedTensorType::get(sliceShape, outType.getElementType());
    if (!mlir::isa<mlir::RankedTensorType>(op->getResult(0).getType()))
      outType = sliceType;

    // Sanity check (only meaningful for static output dims): computed
    // sizes must match the IR-inferred output type. If they diverge we
    // have an unsupported corner case and should fall through to the
    // native op rather than silently produce wrong shapes. Dynamic output
    // dims are intentionally skipped -- the IR cannot tell us what value
    // to compare against.
    for (int64_t i : llvm::seq<int64_t>(rank)) {
      if (outType.isDynamicDim(i))
        continue;
      auto attr = llvm::dyn_cast_if_present<mlir::Attribute>(sizes[i]);
      auto intAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(attr);
      if (!intAttr || intAttr.getInt() != outType.getDimSize(i))
        return rewriter.notifyMatchFailure(
            op, "computed slice size does not match inferred output");
    }

    // The last check that can fail; no IR has been created before it.
    mlir::Value context;
    if (!reversedAxes.empty()) {
      auto ctxOrFailure = getContextArg(op, rewriter);
      if (mlir::failed(ctxOrFailure))
        return rewriter.notifyMatchFailure(op, "missing context argument");
      context = *ctxOrFailure;
    }

    llvm::SmallVector<mlir::Value> dims(rank);
    auto dimOf = [&](int64_t i) {
      if (!dims[i])
        dims[i] = mlir::tensor::DimOp::create(rewriter, loc, data, i);
      return dims[i];
    };
    for (int64_t i : llvm::seq<int64_t>(rank))
      if (dataType.isDynamicDim(i) && !seenAxes.contains(i))
        sizes[i] = dimOf(i);

    // A dynamic axis applies the positive-step ONNX clamp to `tensor.dim`.
    // The sign of each constant bound is known here, so a non-negative bound
    // is min(v, dim) and a negative one max(v + dim, 0). An empty slice may
    // start at dim, which extract_slice rejects, and any in-range offset
    // selects the same nothing, so it starts at 0.
    for (size_t k : dynamicAxisSlots) {
      int64_t axis = axesVec[k] < 0 ? axesVec[k] + rank : axesVec[k];
      const int64_t step = stepsVec[k];
      mlir::Value dim = dimOf(axis);
      mlir::Value zero = mlir::arith::ConstantIndexOp::create(rewriter, loc, 0);
      auto bound = [&](int64_t v) -> mlir::Value {
        mlir::Value c = mlir::arith::ConstantIndexOp::create(rewriter, loc, v);
        if (v >= 0)
          return mlir::arith::MinSIOp::create(rewriter, loc, c, dim);
        mlir::Value shifted =
            mlir::arith::AddIOp::create(rewriter, loc, dim, c);
        return mlir::arith::MaxSIOp::create(rewriter, loc, shifted, zero);
      };
      mlir::Value start = bound(startsVec[k]);
      mlir::Value len =
          mlir::arith::SubIOp::create(rewriter, loc, bound(endsVec[k]), start);
      len = mlir::arith::MaxSIOp::create(rewriter, loc, len, zero);
      if (step > 1)
        len = mlir::arith::CeilDivSIOp::create(
            rewriter, loc, len,
            mlir::arith::ConstantIndexOp::create(rewriter, loc, step));
      mlir::Value isEmpty = mlir::arith::CmpIOp::create(
          rewriter, loc, mlir::arith::CmpIPredicate::eq, len, zero);
      offsets[axis] =
          mlir::arith::SelectOp::create(rewriter, loc, isEmpty, zero, start)
              .getResult();
      if (outType.isDynamicDim(axis))
        sizes[axis] = len;
      // As on a static axis, a stride over at most one element selects
      // nothing and a huge one would overflow the bufferized view's strides.
      const bool atMostOne =
          !outType.isDynamicDim(axis) && outType.getDimSize(axis) <= 1;
      strides[axis] = rewriter.getIndexAttr(atMostOne ? 1 : step);
    }

    auto replaceWith = [&](mlir::Value result) {
      if (result.getType() != outType)
        result = mlir::tensor::CastOp::create(rewriter, loc, outType, result);
      rewriter.replaceOp(op, result);
      return mlir::success();
    };

    if (noInBoundsView) {
      llvm::SmallVector<mlir::Value> dynSizes;
      for (int64_t i : llvm::seq<int64_t>(rank))
        if (sliceType.isDynamicDim(i))
          dynSizes.push_back(mlir::cast<mlir::Value>(sizes[i]));
      return replaceWith(
          mlir::tensor::EmptyOp::create(rewriter, loc, sliceType.getShape(),
                                        sliceType.getElementType(), dynSizes)
              .getResult());
    }

    mlir::OperationState state(
        loc, mlir::tensor::ExtractSliceOp::getOperationName());
    mlir::tensor::ExtractSliceOp::build(rewriter, state, sliceType, data,
                                        offsets, sizes, strides);
    mlir::Value result = rewriter.create(state)->getResult(0);
    if (!reversedAxes.empty()) {
      llvm::SmallVector<mlir::Value> dynSizes;
      for (int64_t i : llvm::seq<int64_t>(rank))
        if (sliceType.isDynamicDim(i))
          dynSizes.push_back(
              mlir::tensor::DimOp::create(rewriter, loc, result, i));
      mlir::Value init =
          mlir::tensor::EmptyOp::create(rewriter, loc, sliceType.getShape(),
                                        sliceType.getElementType(), dynSizes);
      result =
          mlir::hip::ReverseOp::create(rewriter, loc, context, result, init,
                                       rewriter.getI64ArrayAttr(reversedAxes))
              ->getResult(0);
    }
    return replaceWith(result);
  }
};

/// Per-data-axis start and step of a Slice whose parameters are compile-time
/// constants over a static input, resolved with the ONNX negative-index and
/// clamping rules that `wrap_slice` applies at run time. Returns std::nullopt
/// unless every resolved extent equals the static result shape, so a result
/// that is over-allocated (the `Slice(x, k, k, axis)` accumulator seed) keeps
/// the runtime path.
static std::optional<
    std::pair<llvm::SmallVector<int64_t>, llvm::SmallVector<int64_t>>>
resolveStaticSlice(mlir::RankedTensorType dataType,
                   mlir::RankedTensorType resultType,
                   llvm::ArrayRef<int64_t> startsVec,
                   llvm::ArrayRef<int64_t> endsVec,
                   llvm::ArrayRef<int64_t> axesVec,
                   llvm::ArrayRef<int64_t> stepsVec) {
  if (!dataType.hasStaticShape() || !resultType.hasStaticShape() ||
      dataType.getRank() != resultType.getRank())
    return std::nullopt;
  const size_t k = axesVec.size();
  if (startsVec.size() != k || endsVec.size() != k || stepsVec.size() != k)
    return std::nullopt;
  const int64_t rank = dataType.getRank();
  llvm::SmallVector<int64_t> starts(rank, 0), steps(rank, 1);
  llvm::SmallVector<int64_t> extents(dataType.getShape());
  llvm::SmallSet<int64_t, 8> seen;
  for (size_t i = 0; i < k; ++i) {
    int64_t axis = axesVec[i] < 0 ? axesVec[i] + rank : axesVec[i];
    if (axis < 0 || axis >= rank || !seen.insert(axis).second)
      return std::nullopt;
    const int64_t dim = dataType.getDimSize(axis);
    const int64_t step = stepsVec[i];
    // An empty sliced axis has no in-range start for a negative step; the
    // runtime path handles empty inputs.
    if (step == 0 || dim == 0)
      return std::nullopt;
    int64_t start = startsVec[i] < 0 ? startsVec[i] + dim : startsVec[i];
    int64_t end = endsVec[i] < 0 ? endsVec[i] + dim : endsVec[i];
    if (step > 0) {
      start = std::clamp<int64_t>(start, 0, dim);
      end = std::clamp<int64_t>(end, 0, dim);
    } else {
      start = std::clamp<int64_t>(start, 0, dim - 1);
      end = std::clamp<int64_t>(end, -1, dim - 1);
    }
    // Overflow-safe ceiling division; see SliceDecompose.
    const int64_t span = step > 0 ? end - start : start - end;
    const int64_t stride = step > 0
                               ? step
                               : (step == std::numeric_limits<int64_t>::min()
                                      ? std::numeric_limits<int64_t>::max()
                                      : -step);
    starts[axis] = start;
    steps[axis] = step;
    extents[axis] = span > 0 ? 1 + (span - 1) / stride : 0;
  }
  if (llvm::ArrayRef<int64_t>(extents) != resultType.getShape())
    return std::nullopt;
  return std::make_pair(std::move(starts), std::move(steps));
}

/// The Slice as a `tensor.extract_slice` view when every bound is host
/// arithmetic, or null. Offsets and sizes are then index values: no hip.slice
/// runs and nothing is read back, where `wrap_slice` would copy the bounds to
/// the host and synchronize the stream. Flash-Next's EngramGate takes
/// `Slice(attention_mask, -Shape(input_ids)[1], INT64_MAX)` once per decode
/// step that way. Each sliced axis must be dynamic in \p resultType, and every
/// other axis must keep the data extent, so the view's type is the result
/// type.
static mlir::Value buildHostBoundView(mlir::PatternRewriter &rewriter,
                                      mlir::Location loc, mlir::Value data,
                                      mlir::RankedTensorType dataType,
                                      mlir::RankedTensorType resultType,
                                      mlir::Value starts, mlir::Value ends,
                                      llvm::ArrayRef<int64_t> axesVec,
                                      llvm::ArrayRef<int64_t> stepsVec) {
  const int64_t rank = dataType.getRank();
  if (resultType.getRank() != rank)
    return {};
  llvm::SmallVector<int64_t> sliceAt(rank, -1);
  for (auto [k, a] : llvm::enumerate(axesVec)) {
    int64_t axis = a < 0 ? a + rank : a;
    if (axis < 0 || axis >= rank || sliceAt[axis] >= 0 ||
        !resultType.isDynamicDim(axis) ||
        stepsVec[k] > std::numeric_limits<int32_t>::max())
      return {};
    sliceAt[axis] = static_cast<int64_t>(k);
  }
  for (int64_t axis : llvm::seq<int64_t>(rank)) {
    if (sliceAt[axis] < 0 &&
        resultType.getDimSize(axis) != dataType.getDimSize(axis))
      return {};
  }
  llvm::SmallVector<mlir::OpFoldResult> offsets, sizes, strides;
  for (int64_t i : llvm::seq<int64_t>(rank)) {
    mlir::Value dim =
        dataType.isDynamicDim(i)
            ? mlir::tensor::DimOp::create(rewriter, loc, data, i).getResult()
            : mlir::arith::ConstantIndexOp::create(rewriter, loc,
                                                   dataType.getDimSize(i))
                  .getResult();
    if (sliceAt[i] < 0) {
      offsets.push_back(rewriter.getIndexAttr(0));
      sizes.push_back(dataType.isDynamicDim(i)
                          ? mlir::OpFoldResult(dim)
                          : rewriter.getIndexAttr(dataType.getDimSize(i)));
      strides.push_back(rewriter.getIndexAttr(1));
      continue;
    }
    const int64_t k = sliceAt[i];
    mlir::Value s = resolveHostIndex(rewriter, loc, starts, k, 0);
    mlir::Value e = resolveHostIndex(rewriter, loc, ends, k, 0);
    if (!s || !e)
      return {};
    mlir::Value len = buildSliceExtent(rewriter, loc, dim, s, e, stepsVec[k]);
    // An empty view at offset `dim` would point one past the axis; any
    // in-range offset holds the same zero elements.
    mlir::Value zero = mlir::arith::ConstantIndexOp::create(rewriter, loc, 0);
    mlir::Value isEmpty = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, len, zero);
    mlir::Value offset = mlir::arith::SelectOp::create(
        rewriter, loc, isEmpty, zero,
        normalizeSliceBound(rewriter, loc, s, dim));
    offsets.push_back(offset);
    sizes.push_back(len);
    strides.push_back(rewriter.getIndexAttr(stepsVec[k]));
  }
  return mlir::tensor::ExtractSliceOp::create(rewriter, loc, resultType, data,
                                              offsets, sizes, strides);
}

struct SliceToHip : public mlir::RewritePattern {
  SliceToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Slice", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() < 3 || op->getNumOperands() > 5 ||
        op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected 3-5 inputs, 1 output");

    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;

    mlir::Location loc = op->getLoc();
    mlir::Value data = op->getOperand(0);
    mlir::Value starts = op->getOperand(1);
    mlir::Value ends = op->getOperand(2);
    mlir::Value axes = op->getNumOperands() >= 4
                           ? normaliseOptional(op->getOperand(3))
                           : mlir::Value();
    mlir::Value steps = op->getNumOperands() == 5
                            ? normaliseOptional(op->getOperand(4))
                            : mlir::Value();

    auto dataType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
    if (!dataType)
      return rewriter.notifyMatchFailure(op, "data must be ranked tensor");

    // Which axes are sliced, and with what step. Both must be known to compute
    // an extent; a non-constant axes/steps operand leaves every dim on the
    // conservative upper bound below.
    llvm::SmallVector<int64_t> axesVec, stepsVec;
    bool haveAxes = true;
    if (axes)
      haveAxes = mlir::succeeded(
          extractSliceParamVector(op, "hipdnn.slice_axes", axes, axesVec));
    // ONNX: omitted axes are the leading len(starts) axes, not every axis, so
    // the default needs a static starts length.
    if (haveAxes && axesVec.empty()) {
      auto startsType =
          mlir::dyn_cast<mlir::RankedTensorType>(starts.getType());
      if (startsType && startsType.getRank() == 1 &&
          !startsType.isDynamicDim(0) &&
          startsType.getDimSize(0) <= dataType.getRank())
        for (int64_t i : llvm::seq<int64_t>(startsType.getDimSize(0)))
          axesVec.push_back(i);
      else
        haveAxes = false;
    }
    if (steps && haveAxes)
      haveAxes = mlir::succeeded(
          extractSliceParamVector(op, "hipdnn.slice_steps", steps, stepsVec));
    if (haveAxes && stepsVec.empty())
      stepsVec.assign(axesVec.size(), 1);
    if (stepsVec.size() != axesVec.size())
      haveAxes = false;

    // An unranked result gets its shape here, so the over-sized fallback below
    // would not just cost performance: it would be the only shape consumers
    // see, with a zero-filled tail. Every sliced axis needs an exact extent,
    // read back from the device when host arithmetic cannot resolve it.
    bool exactExtent =
        !mlir::isa<mlir::RankedTensorType>(op->getResult(0).getType());
    // A bound host arithmetic cannot resolve is read back from the device, for
    // ranked results too: the data dim is the wrong extent either way. The
    // readback needs constant axes, positive steps, and integer bounds with
    // one entry per axis. A ranked result without them keeps the data dim.
    int64_t numAxes = axesVec.size();
    auto isBoundVector = [numAxes](mlir::Value v) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
      return t && t.getRank() == 1 && t.getDimSize(0) == numAxes &&
             t.getElementType().isSignlessInteger();
    };
    bool positiveSteps =
        llvm::all_of(stepsVec, [](int64_t s) { return s > 0; });
    bool canReadBack = haveAxes && positiveSteps && isBoundVector(starts) &&
                       isBoundVector(ends);
    if (exactExtent) {
      if (!haveAxes)
        return rewriter.notifyMatchFailure(
            op, "unranked result needs constant axes and steps");
      if (!positiveSteps)
        return rewriter.notifyMatchFailure(
            op, "unranked result needs positive steps");
      if (!canReadBack)
        return rewriter.notifyMatchFailure(
            op, "unranked result needs integer starts and ends with one "
                "entry per axis");
    }
    auto boundToHost = [&](mlir::Value bound, int64_t k) -> mlir::Value {
      mlir::Value host = resolveHostIndex(rewriter, loc, bound, k, 0);
      if (host || !canReadBack)
        return host;
      mlir::Value raw =
          readbackShapeEntryToHost(rewriter, loc, context, bound, k);
      return mlir::arith::IndexCastOp::create(rewriter, loc,
                                              rewriter.getIndexType(), raw);
    };

    mlir::RankedTensorType resultType =
        inferSliceResultType(op, dataType, haveAxes ? &axesVec : nullptr);

    auto dataDim = [&](int64_t i) -> mlir::Value {
      if (dataType.isDynamicDim(i))
        return mlir::tensor::DimOp::create(rewriter, loc, data, i).getResult();
      return mlir::arith::ConstantIndexOp::create(rewriter, loc,
                                                  dataType.getDimSize(i))
          .getResult();
    };

    // Bounds that host arithmetic resolves need no hip.slice at all. A loop
    // accumulator seed must keep its full-capacity allocation rather than
    // become a view: one `Value` for both bounds is the seed spelling, and a
    // result feeding a region op or a call may be one whose bounds are equal
    // only at run time.
    bool mayBeSeed = starts == ends ||
                     llvm::any_of(op->getResult(0).getUsers(), [](auto *user) {
                       return user->getNumRegions() != 0 ||
                              mlir::isa<mlir::CallOpInterface>(user);
                     });
    if (haveAxes && positiveSteps && !mayBeSeed && isBoundVector(starts) &&
        isBoundVector(ends)) {
      SmallVector<int64_t> constantStarts, constantEnds;
      const bool constantBounds =
          succeeded(extractSliceParamVector(op, "hipdnn.slice_starts", starts,
                                            constantStarts)) &&
          succeeded(extractSliceParamVector(op, "hipdnn.slice_ends", ends,
                                            constantEnds));
      // SliceDecompose already handles constant bounds. Keep the native
      // fallback for cases it declines, including always-empty seeds.
      if (!constantBounds) {
        if (mlir::Value view =
                buildHostBoundView(rewriter, loc, data, dataType, resultType,
                                   starts, ends, axesVec, stepsVec)) {
          rewriter.replaceOp(op, view);
          return mlir::success();
        }
      }
    }

    // With one `Value` for both bounds and positive steps, every sliced axis
    // is empty at compile time. There is nothing to copy, so the result is a
    // bare tensor.empty and no hip.slice runs.
    if (exactExtent && starts == ends) {
      int64_t rank = dataType.getRank();
      llvm::SmallVector<bool> sliced(rank, false);
      for (int64_t a : axesVec) {
        int64_t axis = a < 0 ? a + rank : a;
        if (axis >= 0 && axis < rank)
          sliced[axis] = true;
      }
      llvm::SmallVector<mlir::Value> sizes;
      for (int64_t i = 0; i < resultType.getRank(); ++i) {
        if (!resultType.isDynamicDim(i))
          continue;
        sizes.push_back(
            sliced[i] ? mlir::arith::ConstantIndexOp::create(rewriter, loc, 0)
                            .getResult()
                      : dataDim(i));
      }
      rewriter.replaceOpWithNewOp<mlir::tensor::EmptyOp>(
          op, resultType.getShape(), resultType.getElementType(), sizes);
      return mlir::success();
    }

    // Compute each dynamic output dim from the slice bounds where possible;
    // see the file header for why the data dim is not an acceptable substitute.
    // Ops materialized by a resolution that then fails are pure and get DCE'd.
    //
    // Where host arithmetic cannot resolve a bound, boundToHost reads it back
    // from the device, as CompressConversion does for its shrinking extent.
    // `wrap_slice` already D2Hs its own bounds and syncs the stream every call,
    // so the readback adds a sync point ahead of the slice but not a new kind
    // of cost. Host arithmetic is still preferred wherever it is available.
    // Only a slice that cannot be read back (non-constant axes, a non-positive
    // step, or bounds that are not one integer entry per axis) keeps the data
    // dim as an upper bound. Hence the debug line below: that fallback is a
    // known performance cliff, and it should be findable without an RGP
    // capture.
    //
    // An unranked result separates capacity from the reported shape. A runtime
    // length that can be zero still allocates the data dim, and an
    // extract_slice of the exact length is what consumers see.
    llvm::SmallVector<mlir::Value> dynSizes;
    llvm::SmallVector<mlir::OpFoldResult> exactSizes;
    bool needsExactView = false;
    for (int64_t i = 0; i < resultType.getRank(); ++i) {
      if (!resultType.isDynamicDim(i)) {
        exactSizes.push_back(rewriter.getIndexAttr(resultType.getDimSize(i)));
        continue;
      }
      if (i >= dataType.getRank())
        return rewriter.notifyMatchFailure(
            op, "result rank exceeds data rank — invalid Slice");

      mlir::Value dim = dataDim(i);
      mlir::Value extent, exact;
      // An axis `axes` does not name is not sliced at all, so the data dim is
      // its exact extent rather than a fallback. Only an axis this op really
      // slices can land on the upper bound, so only that is worth reporting --
      // and if `axes` itself was unreadable, any axis might be sliced.
      bool axisIsSliced = !haveAxes;
      bool emptyAccumulatorSeed = false;
      if (haveAxes) {
        for (size_t k = 0; k < axesVec.size(); ++k) {
          int64_t axis =
              axesVec[k] < 0 ? axesVec[k] + dataType.getRank() : axesVec[k];
          if (axis != i)
            continue;
          axisIsSliced = true;
          if (stepsVec[k] <= 0)
            break;
          // One `Value` for both bounds is `Slice(x, k, k, axis)` spelled the
          // way exporters emit it, so the length is zero without resolving
          // anything. Take the data dim directly rather than emitting the
          // arithmetic and the select that would fold back to it. Only a
          // ranked result gets here; the unranked case returned above.
          if (starts == ends) {
            emptyAccumulatorSeed = true;
            break;
          }
          mlir::Value s = boundToHost(starts, k);
          mlir::Value e = boundToHost(ends, k);
          if (s && e) {
            exact = buildSliceExtent(rewriter, loc, dim, s, e, stepsVec[k]);
            extent = buildAllocCapacity(rewriter, loc, dim, exact);
          }
          break;
        }
      }
      if (!extent && axisIsSliced && !emptyAccumulatorSeed)
        LLVM_DEBUG(llvm::dbgs()
                   << "[" DEBUG_TYPE "] slice extent for dim " << i
                   << " falls back to the data dim: no host-resolvable bounds "
                      "(or a non-positive step), so consumers see an upper "
                      "bound rather than the slice length -- "
                   << *op << "\n");
      dynSizes.push_back(extent ? extent : dim);
      exactSizes.push_back(exact ? exact : (extent ? extent : dim));
      needsExactView |= exactExtent && exact;
    }
    mlir::Value init =
        mlir::tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                      resultType.getElementType(), dynSizes);

    auto hipOp = mlir::hip::SliceOp::create(
        rewriter, loc, context, data, starts, ends, axes, steps, init,
        /*static_starts=*/nullptr, /*static_steps=*/nullptr);
    llvm::SmallVector<int64_t> startsVec, endsVec;
    if (haveAxes &&
        mlir::succeeded(extractSliceParamVector(op, "hipdnn.slice_starts",
                                                starts, startsVec)) &&
        mlir::succeeded(
            extractSliceParamVector(op, "hipdnn.slice_ends", ends, endsVec))) {
      if (auto resolved = resolveStaticSlice(dataType, resultType, startsVec,
                                             endsVec, axesVec, stepsVec)) {
        hipOp.setStaticStartsAttr(
            rewriter.getDenseI64ArrayAttr(resolved->first));
        hipOp.setStaticStepsAttr(
            rewriter.getDenseI64ArrayAttr(resolved->second));
      }
    }
    mlir::Value result = hipOp->getResult(0);
    if (needsExactView) {
      int64_t rank = resultType.getRank();
      llvm::SmallVector<mlir::OpFoldResult> offsets(rank,
                                                    rewriter.getIndexAttr(0));
      llvm::SmallVector<mlir::OpFoldResult> strides(rank,
                                                    rewriter.getIndexAttr(1));
      result = mlir::tensor::ExtractSliceOp::create(
          rewriter, loc, resultType, result, offsets, exactSizes, strides);
    }
    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

} // namespace

void populateSliceConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx) {
  patterns.add<SliceDecompose, SliceToHip>(ctx);
}

} // namespace hip
} // namespace mlir
