/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- BatchIndependence.cpp - Do samples of a batch stay apart? ----------===//
//
// A batch padded with filler rows up to a compiled batch size gives the right
// first rows only if no op lets one sample read another. This analysis
// follows the batch axis through the ONNX ops of @main_graph, starting from
// axis 0 of every argument whose dim 0 is dynamic, and accepts only ops on an
// allow-list that keep that axis apart. Anything else that touches a batched
// value is rejected: unknown = not independent.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"

#include <optional>
#include <string>

namespace mlir::hip {
#define GEN_PASS_DEF_CHECKBATCHINDEPENDENCEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// Where a value keeps its batch: no batch (computed from constants and
/// unbatched inputs only), a batch axis, or a shape vector read from a
/// batched value (Shape and what is computed from it), which may only size a
/// Reshape.
struct BatchState {
  enum Kind { Free, Axis, ShapeOf } kind = Free;
  int64_t axis = 0;
  static BatchState free() { return {}; }
  static BatchState at(int64_t a) { return {Axis, a}; }
  static BatchState shapeOf() { return {ShapeOf, 0}; }
};

// Ops applied element by element, with ONNX (numpy) broadcasting between the
// operands.
const llvm::StringSet<> kElementwise = {
    "onnx.Abs",         "onnx.Acos",        "onnx.Add",
    "onnx.And",         "onnx.Asin",        "onnx.Atan",
    "onnx.BitShift",    "onnx.Cast",        "onnx.Ceil",
    "onnx.Celu",        "onnx.Clip",        "onnx.Cos",
    "onnx.Div",         "onnx.Elu",         "onnx.Equal",
    "onnx.Erf",         "onnx.Exp",         "onnx.Floor",
    "onnx.Gelu",        "onnx.Greater",     "onnx.GreaterOrEqual",
    "onnx.HardSigmoid", "onnx.HardSwish",   "onnx.Identity",
    "onnx.IsInf",       "onnx.IsNaN",       "onnx.LeakyRelu",
    "onnx.Less",        "onnx.LessOrEqual", "onnx.Log",
    "onnx.Max",         "onnx.Mean",        "onnx.Min",
    "onnx.Mish",        "onnx.Mod",         "onnx.Mul",
    "onnx.Neg",         "onnx.Not",         "onnx.Or",
    "onnx.Pow",         "onnx.PRelu",       "onnx.Reciprocal",
    "onnx.Relu",        "onnx.Round",       "onnx.Selu",
    "onnx.Shrink",      "onnx.Sigmoid",     "onnx.Sign",
    "onnx.Sin",         "onnx.Softplus",    "onnx.Softsign",
    "onnx.Sqrt",        "onnx.Sub",         "onnx.Sum",
    "onnx.Tan",         "onnx.Tanh",        "onnx.ThresholdedRelu",
    "onnx.Where",       "onnx.Xor"};

// Ops whose operand 0 carries the batch at axis 0 into result axis 0 and whose
// other operands are parameters (filters, scales, statistics).
const llvm::StringSet<> kBatchAxisZero = {"onnx.AveragePool",
                                          "onnx.BatchNormalization",
                                          "onnx.Conv",
                                          "onnx.ConvInteger",
                                          "onnx.ConvTranspose",
                                          "onnx.DepthToSpace",
                                          "onnx.GlobalAveragePool",
                                          "onnx.GlobalLpPool",
                                          "onnx.GlobalMaxPool",
                                          "onnx.InstanceNormalization",
                                          "onnx.LRN",
                                          "onnx.LpPool",
                                          "onnx.MaxPool",
                                          "onnx.QLinearConv",
                                          "onnx.Resize",
                                          "onnx.SpaceToDepth",
                                          "onnx.Upsample"};

// Reductions over `axes` (attribute, or operand 1 from opset 18).
const llvm::StringSet<> kReduce = {"onnx.ReduceL1",     "onnx.ReduceL2",
                                   "onnx.ReduceLogSum", "onnx.ReduceLogSumExp",
                                   "onnx.ReduceMax",    "onnx.ReduceMean",
                                   "onnx.ReduceMin",    "onnx.ReduceProd",
                                   "onnx.ReduceSum",    "onnx.ReduceSumSquare"};

// Ops that pass shape vectors along.
const llvm::StringSet<> kShapeArith = {
    "onnx.Cast",  "onnx.Concat",  "onnx.Gather",   "onnx.Identity",
    "onnx.Slice", "onnx.Squeeze", "onnx.Unsqueeze"};

std::optional<int64_t> intAttr(Operation *op, StringRef name) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(name))
    return attr.getValue().getSExtValue();
  return std::nullopt;
}

std::optional<SmallVector<int64_t>> intsAttr(Operation *op, StringRef name) {
  auto attr = op->getAttrOfType<ArrayAttr>(name);
  if (!attr)
    return std::nullopt;
  SmallVector<int64_t> out;
  for (Attribute a : attr) {
    auto i = dyn_cast<IntegerAttr>(a);
    if (!i)
      return std::nullopt;
    out.push_back(i.getValue().getSExtValue());
  }
  return out;
}

/// The integers of an `onnx.Constant` (or `arith.constant`) operand.
std::optional<SmallVector<int64_t>> constantInts(Value v) {
  Operation *def = v ? v.getDefiningOp() : nullptr;
  if (!def)
    return std::nullopt;
  DenseElementsAttr dense = def->getAttrOfType<DenseElementsAttr>("value");
  if (!dense || !dense.getElementType().isIntOrIndex())
    return std::nullopt;
  SmallVector<int64_t> out;
  for (const APInt &x : dense.getValues<APInt>())
    out.push_back(x.getSExtValue());
  return out;
}

/// The floats of an `onnx.Constant` (or `arith.constant`) operand.
std::optional<SmallVector<double>> constantFloats(Value v) {
  Operation *def = v ? v.getDefiningOp() : nullptr;
  if (!def)
    return std::nullopt;
  DenseElementsAttr dense = def->getAttrOfType<DenseElementsAttr>("value");
  if (!dense || !isa<FloatType>(dense.getElementType()))
    return std::nullopt;
  SmallVector<double> out;
  for (const APFloat &x : dense.getValues<APFloat>())
    out.push_back(x.convertToDouble());
  return out;
}

bool isNone(Value v) { return !v || isa<NoneType>(v.getType()); }

int64_t rankOf(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t ? t.getRank() : -1;
}

/// The extent of `v` at `axis` (kDynamic when unknown, -1 for an unranked or
/// out-of-range axis).
int64_t dimOf(Value v, int64_t axis) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (!t || axis < 0 || axis >= t.getRank())
    return -1;
  return t.getDimSize(axis);
}

int64_t normalize(int64_t axis, int64_t rank) {
  return axis < 0 ? axis + rank : axis;
}

class Analysis {
public:
  explicit Analysis(std::string &reason) : reason(reason) {}

  bool run(func::FuncOp func) {
    for (BlockArgument arg : func.getArguments()) {
      auto t = dyn_cast<RankedTensorType>(arg.getType());
      if (t && t.getRank() > 0 && t.isDynamicDim(0))
        states[arg] = BatchState::at(0);
    }
    for (Operation &op : func.getBody().front()) {
      // MorphiZen ends @main_graph with onnx.Return.
      if (isa<func::ReturnOp>(op) ||
          op.getName().getStringRef() == "onnx.Return") {
        for (Value v : op.getOperands()) {
          BatchState s = stateOf(v);
          if (s.kind != BatchState::Axis || s.axis != 0)
            return reject(&op, "a graph output does not carry the batch at "
                               "dim 0");
        }
        continue;
      }
      if (!visit(&op))
        return false;
    }
    return true;
  }

private:
  std::string &reason;
  llvm::DenseMap<Value, BatchState> states;

  BatchState stateOf(Value v) const {
    auto it = states.find(v);
    return it == states.end() ? BatchState::free() : it->second;
  }

  bool reject(Operation *op, const std::string &why) {
    reason = op->getName().getStringRef().str() + ": " + why;
    return false;
  }

  void setAll(Operation *op, BatchState s) {
    for (Value r : op->getResults())
      states[r] = s;
  }

  bool visit(Operation *op) {
    StringRef name = op->getName().getStringRef();
    bool anyBatch = false, anyShape = false;
    for (Value v : op->getOperands()) {
      BatchState s = stateOf(v);
      anyBatch |= s.kind == BatchState::Axis;
      anyShape |= s.kind == BatchState::ShapeOf;
    }
    if (op->getNumRegions() != 0) {
      // A subgraph may also read outer values it does not take as operands.
      bool batched = anyBatch || anyShape;
      op->walk([&](Operation *inner) {
        for (Value v : inner->getOperands())
          batched |= stateOf(v).kind != BatchState::Free;
      });
      return !batched || reject(op, "control flow over a batched value");
    }
    if (!anyBatch && !anyShape)
      return true; // unbatched values stay unbatched

    if (anyShape && !anyBatch) {
      if (!kShapeArith.contains(name))
        return reject(op, "uses the batch size as data");
      setAll(op, BatchState::shapeOf());
      return true;
    }
    if (name == "onnx.Shape") {
      setAll(op, BatchState::shapeOf());
      return true;
    }
    if (name == "onnx.Reshape")
      return visitReshape(op);
    if (anyShape)
      return reject(op, "uses the batch size as data");

    if (kElementwise.contains(name))
      return visitElementwise(op);
    if (name == "onnx.QuantizeLinear" || name == "onnx.DequantizeLinear")
      return visitQdq(op);
    if (kBatchAxisZero.contains(name))
      return visitBatchAxisZero(op);
    if (kReduce.contains(name) || name == "onnx.ArgMax" ||
        name == "onnx.ArgMin")
      return visitReduce(op);
    if (name == "onnx.Softmax" || name == "onnx.LogSoftmax" ||
        name == "onnx.Hardmax" || name == "onnx.LayerNormalization")
      return visitNormalize(op);
    if (name == "onnx.Concat" || name == "onnx.Split")
      return visitAlongAxis(op);
    if (name == "onnx.Slice")
      return visitSlice(op);
    if (name == "onnx.Transpose")
      return visitTranspose(op);
    if (name == "onnx.Flatten")
      return visitFlatten(op);
    if (name == "onnx.Squeeze" || name == "onnx.Unsqueeze")
      return visitSqueeze(op);
    if (name == "onnx.Gather")
      return visitGather(op);
    if (name == "onnx.MatMul" || name == "onnx.MatMulInteger" ||
        name == "onnx.QLinearMatMul")
      return visitMatMul(op);
    if (name == "onnx.Gemm")
      return visitGemm(op);
    return reject(op, "not on the batch-independent op list");
  }

  /// Every batched operand, aligned to the result rank, must sit at the same
  /// result axis; an unbatched operand must broadcast (extent 1 or absent)
  /// there.
  bool visitElementwise(Operation *op) {
    int64_t r = rankOf(op->getResult(0));
    if (r < 0)
      return reject(op, "unranked result");
    std::optional<int64_t> axis;
    for (Value v : op->getOperands()) {
      BatchState s = stateOf(v);
      if (s.kind != BatchState::Axis)
        continue;
      int64_t aligned = s.axis + (r - rankOf(v));
      if (axis && *axis != aligned)
        return reject(op, "operands carry the batch on different axes");
      axis = aligned;
    }
    for (Value v : op->getOperands()) {
      if (isNone(v) || stateOf(v).kind == BatchState::Axis)
        continue;
      int64_t own = *axis - (r - rankOf(v));
      if (own >= 0 && dimOf(v, own) != 1)
        return reject(op, "an unbatched operand has an extent other than 1 "
                          "on the batch axis");
    }
    setAll(op, BatchState::at(*axis));
    return true;
  }

  bool onlyOperandZeroBatched(Operation *op) {
    for (Value v : op->getOperands().drop_front())
      if (stateOf(v).kind != BatchState::Free)
        return false;
    return stateOf(op->getOperand(0)).kind == BatchState::Axis;
  }

  bool visitQdq(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched scale or zero point");
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    int64_t axis = normalize(intAttr(op, "axis").value_or(1), r);
    if (op->getNumOperands() > 1 && rankOf(op->getOperand(1)) > 0 &&
        axis == s.axis)
      return reject(op, "per-axis quantization along the batch axis");
    setAll(op, s);
    return true;
  }

  /// Resize / Upsample keep the samples apart only when axis 0 is not
  /// rescaled: its scale is 1 (a constant), or `axes` (Resize-18) leaves it
  /// out. A `sizes` operand cannot be checked: the batch is dynamic, so no
  /// constant size equals it.
  bool resizeKeepsBatch(Operation *op) {
    bool resize = op->getName().getStringRef() == "onnx.Resize";
    int64_t r = rankOf(op->getOperand(0));
    std::optional<size_t> scaled0 = 0; // index of axis 0 among the scales
    if (auto axes = intsAttr(op, "axes")) {
      scaled0.reset();
      for (auto [i, a] : llvm::enumerate(*axes))
        if (normalize(a, r) == 0)
          scaled0 = i;
    }
    if (!scaled0)
      return true;
    auto operand = [&](unsigned i) {
      return i < op->getNumOperands() ? op->getOperand(i) : Value();
    };
    Value sizes = resize ? operand(3) : Value();
    if (!isNone(sizes))
      return false;
    std::optional<SmallVector<double>> scales;
    if (auto attr = op->getAttrOfType<ArrayAttr>("scales")) { // Upsample-7
      scales = SmallVector<double>();
      for (Attribute a : attr)
        if (auto f = dyn_cast<FloatAttr>(a))
          scales->push_back(f.getValueAsDouble());
    } else if (!isNone(operand(resize ? 2 : 1))) {
      scales = constantFloats(operand(resize ? 2 : 1));
    }
    return scales && scales->size() > *scaled0 && (*scales)[*scaled0] == 1.0;
  }

  bool visitBatchAxisZero(Operation *op) {
    if (!onlyOperandZeroBatched(op) || stateOf(op->getOperand(0)).axis != 0)
      return reject(op, "the batch is not on axis 0 of the data operand");
    StringRef name = op->getName().getStringRef();
    if ((name == "onnx.Resize" || name == "onnx.Upsample") &&
        !resizeKeepsBatch(op))
      return reject(op, "rescales the batch axis or its scale is not a "
                        "constant 1");
    if (name == "onnx.BatchNormalization" &&
        intAttr(op, "training_mode").value_or(0) != 0)
      return reject(op, "training mode averages over the batch");
    if (!ShapedType::isDynamic(dimOf(op->getResult(0), 0)))
      return reject(op, "the result's dim 0 is not the batch");
    setAll(op, BatchState::at(0));
    return true;
  }

  bool visitReduce(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched reduction axes");
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    std::optional<SmallVector<int64_t>> axes;
    if (auto single = intAttr(op, "axis"))
      axes = SmallVector<int64_t>{*single}; // ArgMax / ArgMin
    else if (auto attr = intsAttr(op, "axes"))
      axes = attr;
    else if (op->getNumOperands() > 1 && !isNone(op->getOperand(1)))
      axes = constantInts(op->getOperand(1));
    else if (op->getName().getStringRef().starts_with("onnx.Arg"))
      axes = SmallVector<int64_t>{0};
    if (!axes || axes->empty())
      return reject(op, "reduces every axis or its axes are not constant");
    bool keepdims = intAttr(op, "keepdims").value_or(1) != 0;
    int64_t out = s.axis;
    for (int64_t a : *axes) {
      a = normalize(a, r);
      if (a == s.axis)
        return reject(op, "reduces over the batch axis");
      if (a < s.axis && !keepdims)
        --out;
    }
    setAll(op, BatchState::at(out));
    return true;
  }

  /// Normalizes over `axis` (Softmax from opset 13) or axes [axis, rank)
  /// (LayerNormalization, and Softmax before opset 13). Requiring the batch
  /// axis below `axis` is safe for both meanings.
  bool visitNormalize(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched parameters");
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    int64_t axis = normalize(intAttr(op, "axis").value_or(-1), r);
    if (s.axis >= axis)
      return reject(op, "normalizes over the batch axis");
    // LayerNormalization's mean / inv-std-dev outputs keep the batch too.
    setAll(op, s);
    return true;
  }

  bool visitAlongAxis(Operation *op) {
    StringRef name = op->getName().getStringRef();
    bool concat = name == "onnx.Concat";
    int64_t r = rankOf(op->getOperand(0));
    int64_t axis = normalize(intAttr(op, "axis").value_or(0), r);
    BatchState s = stateOf(op->getOperand(0));
    ValueRange data = concat ? ValueRange(op->getOperands())
                             : ValueRange(op->getOperands().take_front());
    for (Value v : data) {
      BatchState o = stateOf(v);
      if (o.kind != BatchState::Axis || o.axis != s.axis)
        return reject(op, "joins unbatched data or data batched on another "
                          "axis");
    }
    if (!concat)
      for (Value v : op->getOperands().drop_front())
        if (stateOf(v).kind != BatchState::Free)
          return reject(op, "batched split sizes");
    if (axis == s.axis)
      return reject(op, concat ? "concatenates along the batch axis"
                               : "splits along the batch axis");
    setAll(op, s);
    return true;
  }

  bool visitSlice(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched slice bounds");
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    std::optional<SmallVector<int64_t>> axes;
    if (op->getNumOperands() > 3 && !isNone(op->getOperand(3)))
      axes = constantInts(op->getOperand(3));
    else if (op->getNumOperands() > 1) {
      // No axes: the bounds apply to axes 0, 1, ..., which include the batch.
      return reject(op, "slices the batch axis");
    } else {
      axes = intsAttr(op, "axes"); // Slice-1
    }
    if (!axes)
      return reject(op, "slice axes are not constant");
    for (int64_t a : *axes)
      if (normalize(a, r) == s.axis)
        return reject(op, "slices the batch axis");
    setAll(op, s);
    return true;
  }

  bool visitTranspose(Operation *op) {
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    SmallVector<int64_t> perm;
    if (auto attr = intsAttr(op, "perm"))
      perm = *attr;
    else
      for (int64_t i = r - 1; i >= 0; --i)
        perm.push_back(i);
    for (auto [outAxis, inAxis] : llvm::enumerate(perm))
      if (inAxis == s.axis) {
        setAll(op, BatchState::at(outAxis));
        return true;
      }
    return reject(op, "malformed perm");
  }

  /// A Reshape keeps every sample in its own row when the batch stays dim 0
  /// and the rest of each side has the same element count: element (i, j) of
  /// the flattened rows stays at (i, j). The result's row size comes from its
  /// type, or from a constant shape operand whose dim 0 is 0 (copy, without
  /// allowzero) or -1; a shape computed from Shape of a batched value needs a
  /// static result type.
  bool visitReshape(Operation *op) {
    BatchState s = stateOf(op->getOperand(0));
    if (s.kind != BatchState::Axis || s.axis != 0)
      return reject(op, "the batch is not dim 0 of the data");
    auto in = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!in || !out || out.getRank() == 0 || !out.isDynamicDim(0))
      return reject(op, "the result's dim 0 is not the batch");
    auto rowSize = [](ArrayRef<int64_t> dims) -> int64_t {
      int64_t n = 1;
      for (int64_t d : dims) {
        if (ShapedType::isDynamic(d) || d < 0)
          return -1;
        n *= d;
      }
      return n;
    };
    int64_t inRow = rowSize(in.getShape().drop_front());
    int64_t outRow = rowSize(out.getShape().drop_front());
    std::optional<SmallVector<int64_t>> shape = constantInts(op->getOperand(1));
    if (outRow < 0 && inRow >= 0 && shape && !shape->empty() &&
        intAttr(op, "allowzero").value_or(0) == 0 &&
        ((*shape)[0] == 0 || (*shape)[0] == -1)) {
      int64_t known = 1, inferred = 0;
      for (size_t i = 1; i < shape->size(); ++i) {
        int64_t d = (*shape)[i];
        if (d == 0)
          d = i < static_cast<size_t>(in.getRank()) ? in.getDimSize(i) : -2;
        if (d == -1) {
          ++inferred;
          continue;
        }
        if (ShapedType::isDynamic(d) || d < 0)
          return reject(op, "merges the batch with another dim");
        known *= d;
      }
      // A -1 at dim 0 takes whatever the rows leave, so the rest must be
      // fully given; a -1 elsewhere takes the row's remainder.
      if ((*shape)[0] == -1 && inferred == 0)
        outRow = known;
      else if ((*shape)[0] == 0 && inferred == 1 && known > 0 &&
               inRow % known == 0)
        outRow = inRow;
      else if ((*shape)[0] == 0 && inferred == 0)
        outRow = known;
    }
    if (inRow < 0 || inRow != outRow)
      return reject(op, "merges the batch with another dim");
    setAll(op, BatchState::at(0));
    return true;
  }

  bool visitFlatten(Operation *op) {
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    int64_t axis = normalize(intAttr(op, "axis").value_or(1), r);
    // Flatten folds the dims before `axis` into the result's dim 0 and the
    // rest into dim 1, so the batch survives as dim 0 only for axis 1.
    if (s.axis != 0 || axis != 1)
      return reject(op, "merges the batch with another dim");
    setAll(op, BatchState::at(0));
    return true;
  }

  bool visitSqueeze(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched axes");
    bool unsqueeze = op->getName().getStringRef() == "onnx.Unsqueeze";
    BatchState s = stateOf(op->getOperand(0));
    int64_t inRank = rankOf(op->getOperand(0));
    int64_t outRank = rankOf(op->getResult(0));
    std::optional<SmallVector<int64_t>> axes = intsAttr(op, "axes");
    if (!axes && op->getNumOperands() > 1)
      axes = constantInts(op->getOperand(1));
    if (!axes)
      return reject(op, "axes are not constant");
    if (unsqueeze) {
      // Positions in the result; the input axes fill the others in order.
      llvm::SmallDenseSet<int64_t> inserted;
      for (int64_t a : *axes)
        inserted.insert(normalize(a, outRank));
      int64_t seen = -1;
      for (int64_t i = 0; i < outRank; ++i) {
        if (inserted.contains(i))
          continue;
        if (++seen == s.axis) {
          setAll(op, BatchState::at(i));
          return true;
        }
      }
      return reject(op, "malformed axes");
    }
    int64_t out = s.axis;
    for (int64_t a : *axes) {
      a = normalize(a, inRank);
      if (a == s.axis)
        return reject(op, "squeezes the batch axis");
      if (a < s.axis)
        --out;
    }
    setAll(op, BatchState::at(out));
    return true;
  }

  bool visitGather(Operation *op) {
    if (!onlyOperandZeroBatched(op))
      return reject(op, "batched indices");
    BatchState s = stateOf(op->getOperand(0));
    int64_t r = rankOf(op->getOperand(0));
    int64_t axis = normalize(intAttr(op, "axis").value_or(0), r);
    int64_t indicesRank = rankOf(op->getOperand(1));
    if (axis == s.axis || indicesRank < 0)
      return reject(op, "gathers along the batch axis");
    setAll(op,
           BatchState::at(axis < s.axis ? s.axis + indicesRank - 1 : s.axis));
    return true;
  }

  /// Matrix product: a batched A must keep its batch off the contracted axis
  /// (its last); a batched B must keep it in the leading (broadcast) axes or
  /// on its columns. Operands of QLinearMatMul / MatMulInteger other than
  /// the two matrices are parameters.
  bool visitMatMul(Operation *op) {
    bool qlinear = op->getName().getStringRef() == "onnx.QLinearMatMul";
    Value a = op->getOperand(0);
    Value b = op->getOperand(qlinear ? 3 : 1);
    for (Value v : op->getOperands())
      if (v != a && v != b && stateOf(v).kind != BatchState::Free)
        return reject(op, "batched parameters");
    int64_t r = rankOf(op->getResult(0));
    int64_t ra = rankOf(a), rb = rankOf(b);
    if (r < 2 || ra < 2 || rb < 2)
      return reject(op, "a vector operand");
    std::optional<int64_t> axis;
    BatchState sa = stateOf(a), sb = stateOf(b);
    if (sa.kind == BatchState::Axis) {
      if (sa.axis == ra - 1)
        return reject(op, "contracts over the batch axis");
      axis = sa.axis + (r - ra);
    }
    if (sb.kind == BatchState::Axis) {
      if (sb.axis == rb - 2)
        return reject(op, "contracts over the batch axis");
      int64_t aligned = sb.axis + (r - rb);
      if (axis && *axis != aligned)
        return reject(op, "operands carry the batch on different axes");
      axis = aligned;
    }
    // A batch in the broadcast (leading) axes must not meet an unbatched
    // operand with an extent other than 1 there.
    if (*axis < r - 2) {
      for (Value v : {a, b}) {
        if (stateOf(v).kind == BatchState::Axis)
          continue;
        int64_t own = *axis - (r - rankOf(v));
        if (own >= 0 && dimOf(v, own) != 1)
          return reject(op, "an unbatched operand has an extent other than "
                            "1 on the batch axis");
      }
    }
    setAll(op, BatchState::at(*axis));
    return true;
  }

  bool visitGemm(Operation *op) {
    if (!onlyOperandZeroBatched(op) || stateOf(op->getOperand(0)).axis != 0 ||
        intAttr(op, "transA").value_or(0) != 0)
      return reject(op, "the batch is not the rows of A");
    if (op->getNumOperands() > 2 && !isNone(op->getOperand(2)) &&
        rankOf(op->getOperand(2)) == 2 && dimOf(op->getOperand(2), 0) != 1)
      return reject(op, "C has rows of its own");
    setAll(op, BatchState::at(0));
    return true;
  }
};

struct CheckBatchIndependencePass
    : impl::CheckBatchIndependencePassBase<CheckBatchIndependencePass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::string reason;
    bool independent = isBatchIndependent(module, reason);
    module->setAttr("hip.batch_independent",
                    BoolAttr::get(&getContext(), independent));
    if (!independent)
      module.emitRemark() << "not batch-independent: " << reason;
  }
};

} // namespace

bool isBatchIndependent(ModuleOp module, std::string &reason) {
  auto func = module.lookupSymbol<func::FuncOp>("main_graph");
  if (!func || func.isExternal() || !func.getBody().hasOneBlock()) {
    reason = "no @main_graph";
    return false;
  }
  Analysis analysis(reason);
  return analysis.run(func);
}

} // namespace mlir::hip
