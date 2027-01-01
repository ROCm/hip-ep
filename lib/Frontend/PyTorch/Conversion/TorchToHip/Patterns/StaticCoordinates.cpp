/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

constexpr int64_t coordinateLimit = 4096;

RankedTensorType getCoordinateType(Value value) {
  auto type = dyn_cast<Torch::ValueTensorType>(value.getType());
  if (!type || !type.hasSizes() || !type.hasDtype() ||
      (!type.getDtype().isF32() && !type.getDtype().isSignedInteger(64)))
    return {};
  int64_t count = 1;
  for (int64_t dim : type.getSizes()) {
    if (dim <= 0 || dim > coordinateLimit / count)
      return {};
    count *= dim;
  }
  return RankedTensorType::get(type.getSizes(), type.getDtype());
}

DenseElementsAttr getLiteral(Value value) {
  auto literal = value.getDefiningOp<Torch::ValueTensorLiteralOp>();
  return literal ? dyn_cast<DenseElementsAttr>(literal.getValue())
                 : DenseElementsAttr{};
}

template <typename T> std::optional<T> scalar(Value value) {
  int64_t integer;
  if (matchPattern(value, Torch::m_TorchConstantInt(&integer)))
    return static_cast<T>(integer);
  if constexpr (std::is_same_v<T, float>) {
    double number;
    if (matchPattern(value, Torch::m_TorchConstantFloat(&number)) &&
        std::isfinite(static_cast<float>(number)))
      return static_cast<float>(number);
  }
  return std::nullopt;
}

bool defaultOrFalse(Value value) {
  bool isTrue;
  return isa<Torch::NoneType>(value.getType()) ||
         (matchPattern(value, Torch::m_TorchConstantBool(&isTrue)) && !isTrue);
}

bool defaultOrType(Value value, Type element) {
  int64_t dtype;
  return (isa<Torch::NoneType>(value.getType()) &&
          element.isSignedInteger(64)) ||
         (matchPattern(value, Torch::m_TorchConstantInt(&dtype)) &&
          dtype == static_cast<int64_t>(Torch::getScalarTypeForType(element)));
}

bool isCoordinateOp(Operation *op) {
  return isa<Torch::AtenToDtypeOp, Torch::AtenAddScalarOp,
             Torch::AtenSubScalarOp, Torch::AtenMulScalarOp, Torch::AtenClampOp,
             Torch::AtenFloorOp, Torch::AtenAbsOp, Torch::AtenUnsqueezeOp,
             Torch::AtenViewOp, Torch::AtenSubTensorOp>(op);
}

// Fold ranges that feed an index list. Anything else that reads a range, or a
// value computed from it, reads the same values from a literal, as the
// interpolation weights and the causal mask built next to an index lookup do.
// A range that escapes as a graph result is the exception: it keeps its device
// semantics and is not folded.
bool inspectUses(Value value, llvm::DenseSet<Value> &visited, bool &hasIndex) {
  if (!visited.insert(value).second)
    return true;
  for (Operation *user : value.getUsers()) {
    if (auto list = dyn_cast<Torch::PrimListConstructOp>(user)) {
      for (Operation *consumer : list.getResult().getUsers())
        if (isa<Torch::AtenIndexTensorOp, Torch::AtenIndexTensorHackedTwinOp>(
                consumer))
          hasIndex = true;
    } else if (isCoordinateOp(user)) {
      if (!inspectUses(user->getResult(0), visited, hasIndex))
        return false;
    } else if (isa<func::ReturnOp>(user)) {
      return false;
    }
  }
  return true;
}

// arange(end) starts at 0, and arange(start, end) has step 1.
template <typename RangeOp>
DenseElementsAttr foldRange(RangeOp op, RankedTensorType type) {
  if constexpr (!std::is_same_v<RangeOp, Torch::AtenArangeOp>)
    if (scalar<int64_t>(op.getStart()) != 0)
      return {};
  if constexpr (std::is_same_v<RangeOp, Torch::AtenArangeStartStepOp>)
    if (scalar<int64_t>(op.getStep()) != 1)
      return {};
  if (type.getRank() != 1 || !type.getElementType().isSignedInteger(64) ||
      scalar<int64_t>(op.getEnd()) != type.getDimSize(0) ||
      !defaultOrType(op.getDtype(), type.getElementType()) ||
      !defaultOrFalse(op.getPinMemory()) ||
      (!isa<Torch::NoneType>(op.getLayout().getType()) &&
       scalar<int64_t>(op.getLayout()) != 0))
    return {};
  if (!isa<Torch::NoneType>(op.getDevice().getType())) {
    auto device =
        op.getDevice().template getDefiningOp<Torch::ConstantDeviceOp>();
    if (!device || (device.getValue() != "cpu" && device.getValue() != "cuda" &&
                    !device.getValue().starts_with("cuda:")))
      return {};
  }
  llvm::DenseSet<Value> visited;
  bool hasIndex = false;
  if (!inspectUses(op.getResult(), visited, hasIndex) || !hasIndex)
    return {};

  SmallVector<int64_t> values;
  for (int64_t index = 0; index < type.getDimSize(0); ++index)
    values.push_back(index);
  return DenseIntElementsAttr::get(type, ArrayRef<int64_t>(values));
}

DenseElementsAttr foldReshape(Operation *op, DenseElementsAttr input,
                              RankedTensorType type) {
  auto source = cast<RankedTensorType>(input.getType());
  if (source.getElementType() != type.getElementType() ||
      input.getNumElements() != type.getNumElements())
    return {};
  if (auto view = dyn_cast<Torch::AtenViewOp>(op)) {
    SmallVector<int64_t> shape;
    if (!matchPattern(view.getSize(),
                      Torch::m_TorchListOfConstantInts(shape)) ||
        shape != type.getShape())
      return {};
  } else {
    auto unsqueeze = cast<Torch::AtenUnsqueezeOp>(op);
    auto dim = scalar<int64_t>(unsqueeze.getDim());
    if (!dim)
      return {};
    int64_t axis = Torch::toPositiveDim(*dim, source.getRank() + 1);
    if (!Torch::isValidDim(axis, source.getRank() + 1))
      return {};
    SmallVector<int64_t> shape(source.getShape());
    shape.insert(shape.begin() + axis, 1);
    if (shape != type.getShape())
      return {};
  }
  return input.reshape(type);
}

DenseElementsAttr foldCast(Torch::AtenToDtypeOp op, DenseElementsAttr input,
                           RankedTensorType type) {
  if (!defaultOrType(op.getDtype(), type.getElementType()) ||
      !defaultOrFalse(op.getNonBlocking()) || !defaultOrFalse(op.getCopy()) ||
      !isa<Torch::NoneType>(op.getMemoryFormat().getType()))
    return {};
  Type source = input.getElementType();
  Type target = type.getElementType();
  if (source == target)
    return input;
  if (source.isSignedInteger(64) && target.isF32()) {
    SmallVector<float> values;
    for (int64_t item : input.getValues<int64_t>())
      values.push_back(static_cast<float>(item));
    return DenseFPElementsAttr::get(type, ArrayRef<float>(values));
  }
  if (source.isF32() && target.isSignedInteger(64)) {
    SmallVector<int64_t> values;
    for (float item : input.getValues<float>()) {
      constexpr float limit = 0x1p63f;
      if (!std::isfinite(item) || item < -limit || item >= limit)
        return {};
      values.push_back(static_cast<int64_t>(item));
    }
    return DenseIntElementsAttr::get(type, ArrayRef<int64_t>(values));
  }
  return {};
}

template <typename T>
DenseElementsAttr foldScalarOp(Operation *op, DenseElementsAttr input,
                               RankedTensorType type) {
  if (input.getElementType() != type.getElementType())
    return {};
  SmallVector<T> values;
  if (auto clamp = dyn_cast<Torch::AtenClampOp>(op)) {
    auto lower = scalar<T>(clamp.getMin());
    auto upper = scalar<T>(clamp.getMax());
    if ((!lower && !isa<Torch::NoneType>(clamp.getMin().getType())) ||
        (!upper && !isa<Torch::NoneType>(clamp.getMax().getType())))
      return {};
    for (T value : input.getValues<T>()) {
      if (lower && value < *lower)
        value = *lower;
      if (upper && value > *upper)
        value = *upper;
      values.push_back(value);
    }
  } else {
    auto other = scalar<T>(op->getOperand(1));
    if (!other ||
        (op->getNumOperands() == 3 && scalar<T>(op->getOperand(2)) != 1))
      return {};
    for (T value : input.getValues<T>()) {
      if constexpr (std::is_same_v<T, int64_t>) {
        std::optional<int64_t> result;
        if (isa<Torch::AtenAddScalarOp>(op))
          result = llvm::checkedAdd(value, *other);
        else if (isa<Torch::AtenSubScalarOp>(op))
          result = llvm::checkedSub(value, *other);
        else
          result = llvm::checkedMul(value, *other);
        if (!result)
          return {};
        values.push_back(*result);
      } else {
        if (isa<Torch::AtenAddScalarOp>(op))
          values.push_back(value + *other);
        else if (isa<Torch::AtenSubScalarOp>(op))
          values.push_back(value - *other);
        else
          values.push_back(value * *other);
      }
    }
  }
  return DenseElementsAttr::get(type, ArrayRef<T>(values));
}

DenseElementsAttr subtractCoordinates(Torch::AtenSubTensorOp op,
                                      DenseElementsAttr lhs,
                                      RankedTensorType type) {
  auto rhs = getLiteral(op.getOther());
  if (!rhs || !type.getElementType().isF32() || lhs.getType() != type ||
      !rhs.getElementType().isSignedInteger(64) ||
      cast<RankedTensorType>(rhs.getType()).getShape() != type.getShape() ||
      scalar<int64_t>(op.getAlpha()) != 1)
    return {};
  SmallVector<float> values;
  for (auto [left, right] :
       llvm::zip_equal(lhs.getValues<float>(), rhs.getValues<int64_t>()))
    values.push_back(left - static_cast<float>(right));
  return DenseFPElementsAttr::get(type, ArrayRef<float>(values));
}

// scalar - vector over INT64, as in a reflection index: `extent - |i|`.
DenseElementsAttr subtractFromScalar(Torch::AtenSubTensorOp op,
                                     RankedTensorType type) {
  auto lhs = getLiteral(op.getSelf());
  auto rhs = getLiteral(op.getOther());
  if (!lhs || !rhs || lhs.getNumElements() != 1 ||
      !type.getElementType().isSignedInteger(64) ||
      lhs.getElementType() != type.getElementType() ||
      rhs.getElementType() != type.getElementType() ||
      cast<RankedTensorType>(rhs.getType()).getShape() != type.getShape() ||
      scalar<int64_t>(op.getAlpha()) != 1)
    return {};
  int64_t minuend = *lhs.getValues<int64_t>().begin();
  SmallVector<int64_t> values;
  for (int64_t value : rhs.getValues<int64_t>()) {
    std::optional<int64_t> difference = llvm::checkedSub(minuend, value);
    if (!difference)
      return {};
    values.push_back(*difference);
  }
  return DenseIntElementsAttr::get(type, ArrayRef<int64_t>(values));
}

DenseElementsAttr foldAbs(DenseElementsAttr input, RankedTensorType type) {
  if (input.getElementType() != type.getElementType())
    return {};
  if (type.getElementType().isF32()) {
    SmallVector<float> values;
    for (float value : input.getValues<float>())
      values.push_back(std::fabs(value));
    return DenseFPElementsAttr::get(type, ArrayRef<float>(values));
  }
  SmallVector<int64_t> values;
  for (int64_t value : input.getValues<int64_t>()) {
    if (value == std::numeric_limits<int64_t>::min())
      return {};
    values.push_back(value < 0 ? -value : value);
  }
  return DenseIntElementsAttr::get(type, ArrayRef<int64_t>(values));
}

DenseElementsAttr foldCoordinates(Operation *op, RankedTensorType type) {
  if (auto sub = dyn_cast<Torch::AtenSubTensorOp>(op))
    if (DenseElementsAttr folded = subtractFromScalar(sub, type))
      return folded;
  auto input = getLiteral(op->getOperand(0));
  if (!input)
    return {};
  if (isa<Torch::AtenUnsqueezeOp, Torch::AtenViewOp>(op))
    return foldReshape(op, input, type);
  if (cast<RankedTensorType>(input.getType()).getShape() != type.getShape())
    return {};
  if (isa<Torch::AtenAbsOp>(op))
    return foldAbs(input, type);
  if (isa<Torch::AtenFloorOp>(op)) {
    // The source pixel of a resize is floor(scale * (i + 0.5) - 0.5).
    if (!type.getElementType().isF32() ||
        input.getElementType() != type.getElementType())
      return {};
    SmallVector<float> values;
    for (float value : input.getValues<float>())
      values.push_back(std::floor(value));
    return DenseFPElementsAttr::get(type, ArrayRef<float>(values));
  }
  if (auto cast = dyn_cast<Torch::AtenToDtypeOp>(op))
    return foldCast(cast, input, type);
  if (auto sub = dyn_cast<Torch::AtenSubTensorOp>(op))
    return subtractCoordinates(sub, input, type);
  return type.getElementType().isF32() ? foldScalarOp<float>(op, input, type)
                                       : foldScalarOp<int64_t>(op, input, type);
}

} // namespace

void hip::pytorch::foldStaticIndexCoordinates(ModuleOp module) {
  IRRewriter rewriter(module.getContext());
  llvm::DenseSet<Value> foldedCoordinates;
  for (auto function : module.getOps<func::FuncOp>()) {
    for (Block &block : function.getBody()) {
      for (Operation &op : llvm::make_early_inc_range(block)) {
        const bool isRange = isa<Torch::AtenArangeOp, Torch::AtenArangeStartOp,
                                 Torch::AtenArangeStartStepOp>(op);
        // A reflection computes `extent - |i|`, whose folded operand is the
        // second one of the subtraction.
        const bool fromOperand =
            isCoordinateOp(&op) &&
            (foldedCoordinates.contains(op.getOperand(0)) ||
             (isa<Torch::AtenSubTensorOp>(op) &&
              foldedCoordinates.contains(op.getOperand(1))));
        if (!isRange && !fromOperand)
          continue;
        Value result = op.getResult(0);
        auto type = getCoordinateType(result);
        if (!type)
          continue;
        auto literal = llvm::TypeSwitch<Operation *, DenseElementsAttr>(&op)
                           .Case<Torch::AtenArangeOp, Torch::AtenArangeStartOp,
                                 Torch::AtenArangeStartStepOp>([&](auto range) {
                             return foldRange(range, type);
                           })
                           .Default([&](Operation *coordinate) {
                             return foldCoordinates(coordinate, type);
                           });
        if (literal) {
          rewriter.setInsertionPoint(&op);
          auto constant =
              rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
                  &op, result.getType(), literal);
          foldedCoordinates.insert(constant.getResult());
        }
      }
    }
  }
}
