/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- LstmConversion.cpp - onnx.LSTM decomposition -----------------------===//
//
// ONNX LSTM with the default activations, unrolled over its sequence length
// into ONNX primitives. Per direction, with the gates in the ONNX parameter
// order i, o, f, c:
//
//   gates_t = X_t * W^T + H_{t-1} * R^T + Wb + Rb
//   i, o, f = sigmoid(gates_t[.., 0:3H])      g = tanh(gates_t[.., 3H:4H])
//   C_t = f * C_{t-1} + i * g                 H_t = o * tanh(C_t)
//
// Decomposed rather than given a HIP op of its own: Gemm, Sigmoid, Tanh, Mul
// and Add all already lower, on the HIP kernels and, with the rocMLIR path on,
// with the Gemms as fusion anchors. The recurrence makes each step depend on
// the one before it, so the sequence length must be static; the batch may be
// dynamic.
//
// The input projection does not depend on the state, so it is one Gemm over
// all the steps, with both biases folded into its bias operand. Each step then
// adds its rows of that projection through the C operand of the recurrent
// Gemm.
//
// An omitted or zero-constant initial state keeps the ONNX values, where
// 0 * NaN and 0 * inf are NaN:
//
//   - The first step drops the recurrent Gemm of a zero initial_h only when R
//     is a constant with finite elements, so that 0 * R is exactly 0. Any
//     other R, which includes every initializer the EP passes as an external
//     constant, keeps the product. Over a static batch the state is a zero
//     constant and the Gemm runs as in every other step. Over a dynamic batch
//     every row of 0 * R^T is the same, so it is one [1, 4H] Gemm of a zero
//     row, added to the first step's projection by broadcast.
//   - The forget product of a zero initial_c is kept, as f - f, which equals
//     f * 0 for a sigmoid output: f depends on X and is NaN where an infinite
//     input meets a zero weight, which no compile-time check can rule out.
//
// The arithmetic is in the element type of the node. For f16 every Gemm result
// and every gate rounds to f16, and the projection of a step is rounded before
// its recurrent term is added. The ONNX Runtime CPU LSTM evaluates an f16 node
// in f32 and rounds only its outputs, so an f16 result here is a few f16
// rounding steps further from the exact one at the weight scale of a trained
// layer, and does not drift over the sequence. Computing the Gemm results, the
// gates and the states in f32 from the same f16 weights and inputs would close
// most of that gap, but onnx.Gemm has no form with f16 operands and an f32
// result; widening the whole node to f32 is far slower once its Gemms are
// compute bound. For the same reason a projection or Wb + Rb beyond the f16
// range is inf even where a later term would cancel it, as in the ONNX
// reference evaluator, while ONNX Runtime CPU returns the f32 result. ONNX
// leaves the intermediate precision of an f16 node open. Wb + Rb is rounded
// once, so halves that cancel give 0.
//
// Emitted from the pre-lowering loop rather than convertComputeOps, for the
// reason given at the top of HardSigmoidConversion.cpp: the primitives below
// are converted only because that loop runs to a fixed point.
//
//   Before:
//     %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b, %none, %h0, %c0)
//            {direction = "forward", hidden_size = 8 : si64}
//            : (tensor<2x?x4xf32>, tensor<1x32x4xf32>, tensor<1x32x8xf32>,
//               tensor<1x64xf32>, none, tensor<1x?x8xf32>, tensor<1x?x8xf32>)
//            -> (tensor<2x1x?x8xf32>, none, none)
//   After (%w, %r and %b constant; the second step repeats the first):
//     %xf = "onnx.Reshape"(%x, [-1, 4])                   : tensor<?x4xf32>
//     %p  = "onnx.Gemm"(%xf, %w0, %wb_plus_rb) {transB = 1} : tensor<?x32xf32>
//     %p0, %p1 = "onnx.Split"(%p) {axis = 0}              : tensor<?x32xf32>
//     %h   = "onnx.Squeeze"(%h0, [0])                     : tensor<?x8xf32>
//     %c   = "onnx.Squeeze"(%c0, [0])                     : tensor<?x8xf32>
//     %g0  = "onnx.Gemm"(%h, %r0, %p0) {transB = 1}       : tensor<?x32xf32>
//     %iof_in, %g_in = "onnx.Split"(%g0, [24, 8]) {axis = 1}
//     %iof = "onnx.Sigmoid"(%iof_in)                      : tensor<?x24xf32>
//     %g   = "onnx.Tanh"(%g_in)                           : tensor<?x8xf32>
//     %i, %o, %f = "onnx.Split"(%iof) {axis = 1}          : tensor<?x8xf32>
//     %c1  = "onnx.Add"("onnx.Mul"(%f, %c), "onnx.Mul"(%i, %g))
//     %h1  = "onnx.Mul"(%o, "onnx.Tanh"(%c1))
//     ...
//     %y   = "onnx.Concat"("onnx.Unsqueeze"(%h1, [0, 1]),
//                          "onnx.Unsqueeze"(%h2, [0, 1])) {axis = 0}
//
// A bidirectional LSTM repeats this per direction, the second one walking the
// steps from last to first, and concatenates the two along the direction axis.
//
// Left unconverted: sequence_lens, peepholes, clip, input_forget, non-default
// activations, layout = 1, a dynamic sequence length, and element types other
// than f16 and f32 (the emitted elementwise primitives have no runtime path
// for the rest). The node is not handed to another EP: the onnx.LSTM
// survives conversion, bufferization rejects it, and the whole partition
// falls back to the CPU EP.
//
// Every step is several kernel launches, so a long sequence is launch bound;
// above kLongSequenceSteps the node is still unrolled, since leaving it would
// move the partition to the CPU, but a warning names the cost.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumLstmRewrites,
          "Number of onnx.LSTM ops unrolled into Gemm and elementwise ops");

namespace mlir {
namespace hip {

namespace {

// ONNX LSTM operand and result positions.
constexpr unsigned kX = 0;
constexpr unsigned kW = 1;
constexpr unsigned kR = 2;
constexpr unsigned kB = 3;
constexpr unsigned kSequenceLens = 4;
constexpr unsigned kInitialH = 5;
constexpr unsigned kInitialC = 6;
constexpr unsigned kPeepholes = 7;
constexpr unsigned kMaxOperands = 8;
constexpr unsigned kMaxResults = 3;

// Sequence length above which the unrolling warns. A step is about eleven ops
// per direction, most of them launches.
constexpr int64_t kLongSequenceSteps = 256;

// An optional input the exporter left out: either past the operand list or the
// `none` placeholder the importer uses for an empty input name.
bool isOmitted(mlir::Operation *op, unsigned index) {
  return index >= op->getNumOperands() ||
         mlir::isa<mlir::NoneType>(op->getOperand(index).getType());
}

std::optional<int64_t> readIntAttr(mlir::Operation *op, llvm::StringRef name) {
  // getValue(), not getSInt(): the attribute is si64 from the importer but
  // signless in hand-written IR, and getSInt() asserts on the latter.
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>(name))
    return attr.getValue().getSExtValue();
  return std::nullopt;
}

// True when `activations` is absent or names the schema defaults (f = Sigmoid,
// g = Tanh, h = Tanh, once per direction). ONNX matches these names without
// regard to case.
bool hasDefaultActivations(mlir::Operation *op, int64_t numDirections) {
  mlir::Attribute attr = op->getAttr("activations");
  if (!attr)
    return true;
  auto names = mlir::dyn_cast<mlir::ArrayAttr>(attr);
  if (!names)
    return false;
  if (names.empty())
    return true;
  if (static_cast<int64_t>(names.size()) != 3 * numDirections)
    return false;
  static constexpr llvm::StringLiteral kDefaults[] = {"Sigmoid", "Tanh",
                                                      "Tanh"};
  for (auto [index, element] : llvm::enumerate(names)) {
    auto name = mlir::dyn_cast<mlir::StringAttr>(element);
    if (!name || !name.getValue().equals_insensitive(kDefaults[index % 3]))
      return false;
  }
  return true;
}

// A state the recurrence can skip: every element is a constant zero.
bool isZeroConstant(mlir::Value value) {
  mlir::DenseElementsAttr dense = getConstantDense(value);
  return dense && dense.isSplat() &&
         mlir::isa<mlir::FloatType>(dense.getElementType()) &&
         dense.getSplatValue<llvm::APFloat>().isZero();
}

// A constant with no NaN or infinite element, which a zero factor makes 0.
bool isFiniteConstant(mlir::Value value) {
  mlir::DenseElementsAttr dense = getConstantDense(value);
  if (!dense || !mlir::isa<mlir::FloatType>(dense.getElementType()))
    return false;
  if (dense.isSplat())
    return dense.getSplatValue<llvm::APFloat>().isFinite();
  return llvm::all_of(dense.getValues<llvm::APFloat>(),
                      [](const llvm::APFloat &v) { return v.isFinite(); });
}

int64_t mergeDim(int64_t a, int64_t b) {
  return mlir::ShapedType::isDynamic(a) ? b : a;
}

int64_t rowsOf(mlir::Value value) {
  return mlir::cast<mlir::RankedTensorType>(value.getType()).getDimSize(0);
}

// Builds the ONNX primitives of one decomposition. Every op is created with an
// explicit result type: the converters that pick these ops up read it, and
// nothing re-infers ONNX shapes after the importer.
class OnnxBuilder {
public:
  OnnxBuilder(mlir::PatternRewriter &rewriter, mlir::Location loc,
              mlir::Type elementType)
      : rewriter(rewriter), loc(loc), elementType(elementType) {}

  mlir::RankedTensorType type(llvm::ArrayRef<int64_t> shape) const {
    return mlir::RankedTensorType::get(shape, elementType);
  }

  // ONNX integer attributes are si64; the converters read them with getSInt().
  mlir::NamedAttribute intAttr(llvm::StringRef name, int64_t value) const {
    auto type = mlir::IntegerType::get(rewriter.getContext(), 64,
                                       mlir::IntegerType::Signed);
    return rewriter.getNamedAttr(
        name, mlir::IntegerAttr::get(
                  type, llvm::APInt(64, value, /*isSigned=*/true)));
  }

  mlir::Value constant(mlir::DenseElementsAttr value) const {
    mlir::OperationState state(loc, "onnx.Constant");
    state.addTypes(value.getType());
    state.addAttribute("value", value);
    return rewriter.create(state)->getResult(0);
  }

  // A rank-1 i64 operand: axes, a shape, slice bounds or split lengths.
  mlir::Value indices(llvm::ArrayRef<int64_t> values) const {
    auto type = mlir::RankedTensorType::get(
        {static_cast<int64_t>(values.size())}, rewriter.getI64Type());
    return constant(mlir::DenseElementsAttr::get(type, values));
  }

  mlir::Operation *
  create(llvm::StringRef name, llvm::ArrayRef<mlir::Value> operands,
         llvm::ArrayRef<mlir::Type> resultTypes,
         llvm::ArrayRef<mlir::NamedAttribute> attributes = {}) const {
    mlir::OperationState state(loc, name);
    state.addOperands(operands);
    state.addTypes(resultTypes);
    state.addAttributes(attributes);
    return rewriter.create(state);
  }

  mlir::Value op(llvm::StringRef name, llvm::ArrayRef<mlir::Value> operands,
                 mlir::Type resultType,
                 llvm::ArrayRef<mlir::NamedAttribute> attributes = {}) const {
    return create(name, operands, {resultType}, attributes)->getResult(0);
  }

  // Y = A * B^T [+ C], a [rows, columns] result: the form an exported fully
  // connected layer takes.
  mlir::Value gemmTransB(mlir::Value a, mlir::Value b, mlir::Value c,
                         int64_t rows, int64_t columns) const {
    llvm::SmallVector<mlir::Value, 3> operands{a, b};
    if (c)
      operands.push_back(c);
    return op("onnx.Gemm", operands, type({rows, columns}),
              {intAttr("transB", 1)});
  }

  // Splits `input` along `axis` into pieces of the given extents. `lengths`
  // is the Split operand holding `extents`, null for equal pieces; it is built
  // by the caller so that the steps of an unrolled loop share one constant.
  llvm::SmallVector<mlir::Value> split(mlir::Value input, int64_t axis,
                                       llvm::ArrayRef<int64_t> extents,
                                       mlir::Value lengths = {}) const {
    auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
    llvm::SmallVector<mlir::Type> resultTypes;
    for (int64_t extent : extents) {
      llvm::SmallVector<int64_t> shape(inputType.getShape());
      shape[axis] = extent;
      resultTypes.push_back(type(shape));
    }
    llvm::SmallVector<mlir::Value, 2> operands{input};
    if (lengths)
      operands.push_back(lengths);
    mlir::Operation *splitOp =
        create("onnx.Split", operands, resultTypes, {intAttr("axis", axis)});
    return llvm::SmallVector<mlir::Value>(splitOp->getResults());
  }

  // The Unsqueeze axes operand [0, count).
  mlir::Value leadingAxes(int64_t count) const {
    return indices(llvm::to_vector(llvm::seq<int64_t>(0, count)));
  }

  // `value` with unit dimensions inserted at the leading `count` positions;
  // `axes` is leadingAxes(count), built once when many values share it.
  mlir::Value unsqueezeFront(mlir::Value value, int64_t count,
                             mlir::Value axes = {}) const {
    auto valueType = mlir::cast<mlir::RankedTensorType>(value.getType());
    llvm::SmallVector<int64_t> shape(count, 1);
    llvm::append_range(shape, valueType.getShape());
    return op("onnx.Unsqueeze", {value, axes ? axes : leadingAxes(count)},
              type(shape));
  }

  mlir::Value concat(llvm::ArrayRef<mlir::Value> pieces, int64_t axis) const {
    if (pieces.size() == 1)
      return pieces.front();
    auto first = mlir::cast<mlir::RankedTensorType>(pieces.front().getType());
    llvm::SmallVector<int64_t> shape(first.getShape());
    shape[axis] = 0;
    for (mlir::Value piece : pieces) {
      auto pieceType = mlir::cast<mlir::RankedTensorType>(piece.getType());
      for (int64_t dim : llvm::seq<int64_t>(pieceType.getRank())) {
        if (dim == axis)
          shape[dim] += pieceType.getDimSize(dim);
        else
          shape[dim] = mergeDim(shape[dim], pieceType.getDimSize(dim));
      }
    }
    return op("onnx.Concat", pieces, type(shape), {intAttr("axis", axis)});
  }

  // `value` restricted to index `index` of its leading dimension, which is
  // then dropped: [count, ...] -> [...]. `shape` is the result shape. `count`
  // is passed in because the type may not carry it: with one direction the
  // leading extent is 1 even when the type leaves it dynamic, and Squeeze
  // alone drops it. With several, the value is first cast to the extents known
  // here: a Slice along a dynamic axis is left to the runtime hip.slice
  // instead of becoming a view.
  mlir::Value selectLeading(mlir::Value value, int64_t index, int64_t count,
                            llvm::ArrayRef<int64_t> shape) const {
    if (count != 1) {
      auto valueType = mlir::cast<mlir::RankedTensorType>(value.getType());
      llvm::SmallVector<int64_t> refinedShape{count};
      for (auto [known, dim] :
           llvm::zip_equal(shape, valueType.getShape().drop_front()))
        refinedShape.push_back(mergeDim(known, dim));
      mlir::RankedTensorType refinedType = type(refinedShape);
      if (refinedType != valueType)
        value = mlir::tensor::CastOp::create(rewriter, loc, refinedType, value);
      refinedShape.front() = 1;
      value = op("onnx.Slice",
                 {value, indices({index}), indices({index + 1}), indices({0})},
                 type(refinedShape));
    }
    return op("onnx.Squeeze", {value, indices({0})}, type(shape));
  }

private:
  mlir::PatternRewriter &rewriter;
  mlir::Location loc;
  mlir::Type elementType;
};

// Direction `direction` of a per-direction parameter: [D, ...] -> [...]. A
// constant is sliced at compile time, so the Gemm reads a constant of its own
// rather than a view at an offset into the shared one, which would be copied
// into a contiguous buffer on every inference.
mlir::Value selectDirection(const OnnxBuilder &builder, mlir::Value parameter,
                            int64_t direction) {
  auto parameterType = mlir::cast<mlir::RankedTensorType>(parameter.getType());
  mlir::RankedTensorType sliceType =
      builder.type(parameterType.getShape().drop_front());
  mlir::DenseElementsAttr dense = getConstantDense(parameter);
  if (!dense || dense.getType() != parameterType)
    return builder.selectLeading(parameter, direction,
                                 parameterType.getDimSize(0),
                                 sliceType.getShape());
  if (dense.isSplat())
    return builder.constant(mlir::DenseElementsAttr::get(
        sliceType, dense.getSplatValue<llvm::APFloat>()));
  llvm::ArrayRef<char> raw = dense.getRawData();
  size_t sliceBytes = raw.size() / parameterType.getDimSize(0);
  return builder.constant(mlir::DenseElementsAttr::getFromRawBuffer(
      sliceType, raw.slice(direction * sliceBytes, sliceBytes)));
}

// Wb + Rb of one direction, from B = [D, 8H] laid out as Wb then Rb. Both are
// added to every gate pre-activation, so only their sum is needed.
mlir::Value combinedBias(const OnnxBuilder &builder, mlir::Value bias,
                         int64_t direction, int64_t gateColumns) {
  if (mlir::DenseElementsAttr dense = getConstantDense(bias);
      dense && dense.getType() == bias.getType()) {
    auto values = dense.getValues<llvm::APFloat>();
    int64_t base = direction * 2 * gateColumns;
    llvm::SmallVector<llvm::APFloat> sums;
    sums.reserve(gateColumns);
    for (int64_t column : llvm::seq<int64_t>(gateColumns)) {
      llvm::APFloat sum = values[base + column];
      sum.add(values[base + gateColumns + column],
              llvm::APFloat::rmNearestTiesToEven);
      sums.push_back(sum);
    }
    return builder.constant(
        mlir::DenseElementsAttr::get(builder.type({gateColumns}), sums));
  }
  mlir::Type rowType = builder.type({1, gateColumns});
  mlir::Value axes = builder.indices({0, 1});
  auto half = [&](int64_t begin) {
    return builder.op("onnx.Slice",
                      {bias, builder.indices({direction, begin}),
                       builder.indices({direction + 1, begin + gateColumns}),
                       axes},
                      rowType);
  };
  return builder.op("onnx.Add", {half(0), half(gateColumns)}, rowType);
}

struct LstmDecompose : public mlir::RewritePattern {
  LstmDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.LSTM", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    // Everything is validated before the first op is created: a pattern that
    // gives up midway leaves its ops behind, and the greedy driver then
    // re-runs it without ever converging.
    if (op->getNumOperands() <= kR || op->getNumOperands() > kMaxOperands ||
        op->getNumResults() > kMaxResults)
      return rewriter.notifyMatchFailure(op, "unexpected LSTM arity");

    auto xType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(kX).getType());
    auto wType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(kW).getType());
    auto rType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(kR).getType());
    if (!xType || !wType || !rType || xType.getRank() != 3 ||
        wType.getRank() != 3 || rType.getRank() != 3 ||
        !wType.hasStaticShape() || !rType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "LSTM needs a rank-3 X and static rank-3 W and R");

    mlir::Type elementType = xType.getElementType();
    if (!elementType.isF16() && !elementType.isF32())
      return rewriter.notifyMatchFailure(
          op, "LSTM lowers only f16 and f32 element types");
    if (wType.getElementType() != elementType ||
        rType.getElementType() != elementType)
      return rewriter.notifyMatchFailure(op, "LSTM element types differ");

    const int64_t numDirections = wType.getDimSize(0);
    const int64_t gateColumns = wType.getDimSize(1);
    const int64_t inputSize = wType.getDimSize(2);
    const int64_t hiddenSize = rType.getDimSize(2);
    if (hiddenSize < 1 || inputSize < 1 || gateColumns != 4 * hiddenSize ||
        rType.getDimSize(0) != numDirections ||
        rType.getDimSize(1) != gateColumns)
      return rewriter.notifyMatchFailure(op, "inconsistent W and R shapes");
    if (std::optional<int64_t> attr = readIntAttr(op, "hidden_size");
        attr && *attr != hiddenSize)
      return rewriter.notifyMatchFailure(op, "hidden_size disagrees with R");

    llvm::StringRef direction = "forward";
    if (auto attr = op->getAttrOfType<mlir::StringAttr>("direction"))
      direction = attr.getValue();
    const bool bidirectional = direction == "bidirectional";
    if (!bidirectional && direction != "forward" && direction != "reverse")
      return rewriter.notifyMatchFailure(op, "unknown LSTM direction");
    if (numDirections != (bidirectional ? 2 : 1))
      return rewriter.notifyMatchFailure(
          op, "direction disagrees with the leading extent of W");

    if (readIntAttr(op, "layout").value_or(0) != 0)
      return rewriter.notifyMatchFailure(op, "batch-major layout");
    if (readIntAttr(op, "input_forget").value_or(0) != 0)
      return rewriter.notifyMatchFailure(op, "coupled input and forget gates");
    if (op->getAttr("clip"))
      return rewriter.notifyMatchFailure(op, "clipped LSTM");
    if (!hasDefaultActivations(op, numDirections))
      return rewriter.notifyMatchFailure(op, "non-default activations");
    if (!isOmitted(op, kSequenceLens))
      return rewriter.notifyMatchFailure(op, "per-batch sequence lengths");
    if (!isOmitted(op, kPeepholes))
      return rewriter.notifyMatchFailure(op, "peephole connections");

    const int64_t sequence = xType.getDimSize(0);
    const int64_t batch = xType.getDimSize(1);
    if (mlir::ShapedType::isDynamic(sequence) || sequence < 1)
      return rewriter.notifyMatchFailure(
          op, "LSTM is unrolled, so its sequence length must be static");
    if (batch == 0 ||
        (!xType.isDynamicDim(2) && xType.getDimSize(2) != inputSize))
      return rewriter.notifyMatchFailure(op, "X disagrees with W");

    const bool hasBias = !isOmitted(op, kB);
    if (hasBias) {
      auto biasType =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(kB).getType());
      if (!biasType || biasType.getElementType() != elementType ||
          biasType.getShape() !=
              llvm::ArrayRef<int64_t>{numDirections, 2 * gateColumns})
        return rewriter.notifyMatchFailure(op, "B is not a static [D, 8H]");
    }

    // An initial state is [D, batch, H]; its extents may be unknown.
    const int64_t stateShape[] = {numDirections, batch, hiddenSize};
    auto checkState = [&](unsigned index) {
      if (isOmitted(op, index))
        return true;
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(
          op->getOperand(index).getType());
      return type && type.getElementType() == elementType &&
             mlir::succeeded(
                 mlir::verifyCompatibleShape(type.getShape(), stateShape));
    };
    if (!checkState(kInitialH) || !checkState(kInitialC))
      return rewriter.notifyMatchFailure(
          op, "initial state is not a [D, batch, H] tensor");
    auto isZeroState = [&](unsigned index) {
      return isOmitted(op, index) || isZeroConstant(op->getOperand(index));
    };
    const bool zeroH = isZeroState(kInitialH);
    const bool dropZeroRecurrence = isFiniteConstant(op->getOperand(kR));
    const bool broadcastZeroRecurrence =
        zeroH && !dropZeroRecurrence && mlir::ShapedType::isDynamic(batch);

    // An exporter names an output it does not use with the empty string, and
    // the importer types that result `none`.
    const int64_t sequenceShape[] = {sequence, numDirections, batch,
                                     hiddenSize};
    auto resultType = [&](unsigned index) -> mlir::RankedTensorType {
      if (index >= op->getNumResults())
        return {};
      return mlir::dyn_cast<mlir::RankedTensorType>(
          op->getResult(index).getType());
    };
    bool anyTensorResult = false;
    for (unsigned index : llvm::seq<unsigned>(op->getNumResults())) {
      mlir::Type type = op->getResult(index).getType();
      if (mlir::isa<mlir::NoneType>(type))
        continue;
      mlir::RankedTensorType ranked = resultType(index);
      llvm::ArrayRef<int64_t> expected =
          index == 0 ? llvm::ArrayRef<int64_t>(sequenceShape)
                     : llvm::ArrayRef<int64_t>(stateShape);
      if (!ranked || ranked.getElementType() != elementType ||
          mlir::failed(
              mlir::verifyCompatibleShape(ranked.getShape(), expected)))
        return rewriter.notifyMatchFailure(op, "unexpected LSTM result type");
      anyTensorResult = true;
    }
    if (!anyTensorResult)
      return rewriter.notifyMatchFailure(op, "LSTM has no tensor result");
    const bool needsY = static_cast<bool>(resultType(0));
    const bool needsYh = static_cast<bool>(resultType(1));
    const bool needsYc = static_cast<bool>(resultType(2));

    mlir::Location loc = op->getLoc();
    if (sequence > kLongSequenceSteps)
      op->emitWarning() << "convert-onnx-to-hip: unrolling an LSTM of "
                        << sequence << " steps and " << numDirections
                        << " direction(s); each step is several kernel "
                           "launches, so it is launch bound";
    OnnxBuilder builder(rewriter, loc, elementType);

    // [S, batch, I] -> [S * batch, I]: Gemm is rank-2, and the rows of one
    // step stay adjacent, so the projection splits back into steps.
    const int64_t flatRows =
        mlir::ShapedType::isDynamic(batch) ? batch : sequence * batch;
    mlir::Value flatX = builder.op(
        "onnx.Reshape", {op->getOperand(kX), builder.indices({-1, inputSize})},
        builder.type({flatRows, inputSize}));

    auto zeroRows = [&](int64_t rows) {
      return builder.constant(mlir::DenseElementsAttr::get(
          builder.type({rows, hiddenSize}),
          llvm::APFloat::getZero(
              mlir::cast<mlir::FloatType>(elementType).getFloatSemantics())));
    };

    // The initial state of one direction as [batch, H], or null for a zero
    // state the first step need not read (see the file header): an initial_h
    // whose recurrent term is exactly 0 or is added as one broadcast row, and
    // any zero initial_c, whose forget product the step forms without it.
    auto initialState = [&](unsigned index, int64_t dir) -> mlir::Value {
      if (isZeroState(index)) {
        if (index == kInitialC || dropZeroRecurrence || broadcastZeroRecurrence)
          return {};
        return zeroRows(batch);
      }
      mlir::Value state = op->getOperand(index);
      int64_t rows = mergeDim(
          mlir::cast<mlir::RankedTensorType>(state.getType()).getDimSize(1),
          batch);
      return builder.selectLeading(state, dir, numDirections,
                                   {rows, hiddenSize});
    };

    // Operands every step reads, built once for the whole unrolling.
    mlir::Value gateLengths = builder.indices({3 * hiddenSize, hiddenSize});
    mlir::Value stepAxes = needsY ? builder.leadingAxes(2) : mlir::Value();

    llvm::SmallVector<mlir::Value, 2> ys, finalHs, finalCs;
    for (int64_t dir : llvm::seq<int64_t>(numDirections)) {
      mlir::Value w = selectDirection(builder, op->getOperand(kW), dir);
      mlir::Value r = selectDirection(builder, op->getOperand(kR), dir);
      mlir::Value bias =
          hasBias ? combinedBias(builder, op->getOperand(kB), dir, gateColumns)
                  : mlir::Value();

      mlir::Value projection =
          builder.gemmTransB(flatX, w, bias, flatRows, gateColumns);
      llvm::SmallVector<mlir::Value> stepProjections{projection};
      if (sequence > 1)
        stepProjections =
            builder.split(projection, /*axis=*/0,
                          llvm::SmallVector<int64_t>(sequence, batch));

      mlir::Value h = initialState(kInitialH, dir);
      mlir::Value c = initialState(kInitialC, dir);
      // 0 * R^T of a zero initial_h over a dynamic batch: 0, or NaN in a
      // column whose row of R is not finite, the same for every batch row.
      mlir::Value firstRecurrence =
          broadcastZeroRecurrence
              ? builder.gemmTransB(zeroRows(1), r, {}, 1, gateColumns)
              : mlir::Value();
      const bool reverse = direction == "reverse" || dir == 1;
      llvm::SmallVector<mlir::Value> hidden(sequence);
      for (int64_t step : llvm::seq<int64_t>(sequence)) {
        const int64_t t = reverse ? sequence - 1 - step : step;
        mlir::Value gates = stepProjections[t];
        if (h)
          gates = builder.gemmTransB(
              h, r, gates, mergeDim(rowsOf(h), rowsOf(gates)), gateColumns);
        else if (firstRecurrence)
          gates =
              builder.op("onnx.Add", {gates, firstRecurrence}, gates.getType());
        // i, o and f share one Sigmoid over their three adjacent blocks: one
        // launch instead of three.
        auto blocks = builder.split(gates, /*axis=*/1,
                                    {3 * hiddenSize, hiddenSize}, gateLengths);
        mlir::Value sigmoid =
            builder.op("onnx.Sigmoid", {blocks[0]}, blocks[0].getType());
        mlir::Value candidate =
            builder.op("onnx.Tanh", {blocks[1]}, blocks[1].getType());
        auto iof = builder.split(sigmoid, /*axis=*/1,
                                 {hiddenSize, hiddenSize, hiddenSize});
        mlir::Type stateType = candidate.getType();
        mlir::Value update =
            builder.op("onnx.Mul", {iof[0], candidate}, stateType);
        // f * 0 of a zero initial_c as f - f: the same 0 or NaN for f in
        // [0, 1] or NaN, without broadcasting a scalar 0.
        mlir::Value kept;
        if (c) {
          stateType =
              builder.type({mergeDim(rowsOf(update), rowsOf(c)), hiddenSize});
          kept = builder.op("onnx.Mul", {iof[2], c}, stateType);
        } else {
          kept = builder.op("onnx.Sub", {iof[2], iof[2]}, stateType);
        }
        c = builder.op("onnx.Add", {kept, update}, stateType);
        h = builder.op("onnx.Mul",
                       {iof[1], builder.op("onnx.Tanh", {c}, stateType)},
                       stateType);
        hidden[t] = h;
      }

      if (needsY) {
        // [batch, H] -> [1, 1, batch, H], then stacked along the sequence.
        llvm::SmallVector<mlir::Value> slots;
        for (mlir::Value value : hidden)
          slots.push_back(builder.unsqueezeFront(value, 2, stepAxes));
        ys.push_back(builder.concat(slots, /*axis=*/0));
      }
      if (needsYh)
        finalHs.push_back(builder.unsqueezeFront(h, 1));
      if (needsYc)
        finalCs.push_back(builder.unsqueezeFront(c, 1));
    }

    llvm::SmallVector<mlir::Value, 3> replacements;
    for (unsigned index : llvm::seq<unsigned>(op->getNumResults())) {
      mlir::RankedTensorType declared = resultType(index);
      if (!declared) {
        replacements.push_back(builder.op(
            "onnx.NoValue", {}, op->getResult(index).getType(),
            {rewriter.getNamedAttr("value", rewriter.getUnitAttr())}));
        continue;
      }
      mlir::Value value = index == 0
                              ? builder.concat(ys, /*axis=*/1)
                              : builder.concat(index == 1 ? finalHs : finalCs,
                                               /*axis=*/0);
      // The pieces carry every extent known from any operand, which may be
      // more than the importer inferred for the result.
      if (value.getType() != declared)
        value = mlir::tensor::CastOp::create(rewriter, loc, declared, value);
      replacements.push_back(value);
    }
    rewriter.replaceOp(op, replacements);

    LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] unrolled LSTM: " << sequence
                            << " steps, " << numDirections
                            << " direction(s), hidden " << hiddenSize << "\n");
    ++NumLstmRewrites;
    return mlir::success();
  }
};

} // namespace

void populateLstmDecompositionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx) {
  patterns.add<LstmDecompose>(ctx);
}

} // namespace hip
} // namespace mlir
