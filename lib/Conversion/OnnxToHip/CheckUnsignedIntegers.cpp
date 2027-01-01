/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- CheckUnsignedIntegers.cpp - Refuse ui32 and ui64 compute ----------===//
//
// The runtime has no uint32 or uint64 data type: getHipdnnDataType names both
// by their signed form, so a compare, divide, min, max or cast would read a
// value of 2^31 (2^63) or more as negative. This pass fails on the first op
// with such an operand or result that is not on the list below, and the model
// runs on another execution provider instead of giving wrong values.
//
//===----------------------------------------------------------------------===//

#include "hip/Conversion/OnnxToHip/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::hip {
namespace {

bool isWideUnsigned(Type type) {
  Type element = getElementTypeOrSelf(type);
  return element.isUnsignedInteger(32) || element.isUnsignedInteger(64);
}

// The ops that give the exact result without an unsigned form of their kernel:
// the ops that copy whole elements by their size, and the ops whose result does
// not depend on the sign. Each name here has a numeric test on ui32 and ui64
// (test_bitwise.py, test_unsigned_wide.py).
bool takesWideUnsigned(Operation *op) {
  StringRef name = op->getName().getStringRef();
  auto stringIs = [&](StringRef attribute, StringRef value) {
    auto attr = op->getAttrOfType<StringAttr>(attribute);
    return !attr || attr.getValue() == value;
  };
  // With a reduction a scatter computes, and so does an interpolation.
  if (name == "onnx.ScatterElements" || name == "onnx.ScatterND")
    return stringIs("reduction", "none");
  if (name == "onnx.Resize")
    return stringIs("mode", "nearest");
  if (name == "onnx.Cast" || name == "onnx.CastLike")
    return getElementTypeOrSelf(op->getOperand(0).getType()) ==
           getElementTypeOrSelf(op->getResult(0).getType());
  // The values are copied, but the kernel reads an index or the depth as a
  // signed integer: the largest uint32 index would pick the last class.
  if (name == "onnx.OneHot")
    return !isWideUnsigned(op->getOperand(0).getType()) &&
           !isWideUnsigned(op->getOperand(1).getType());
  // These pass a value on; the walk checks each op of their bodies.
  if (name == "onnx.If" || name == "onnx.Loop" || name == "onnx.Scan" ||
      name == "onnx.Yield")
    return true;
  return llvm::StringSwitch<bool>(name)
      .Cases({"onnx.Constant", "onnx.ConstantOfShape", "onnx.Return",
              "func.return"},
             true)
      .Cases({"onnx.Transpose", "onnx.Reshape", "onnx.Squeeze",
              "onnx.Unsqueeze", "onnx.Flatten", "onnx.Identity"},
             true)
      .Cases({"onnx.Slice", "onnx.Split", "onnx.Concat", "onnx.Expand",
              "onnx.Tile", "onnx.DepthToSpace", "onnx.SpaceToDepth"},
             true)
      .Cases({"onnx.Gather", "onnx.GatherElements", "onnx.GatherND",
              "onnx.Compress", "onnx.Where", "onnx.Trilu", "onnx.Pad"},
             true)
      .Cases({"onnx.Shape", "onnx.Size"}, true)
      .Cases({"onnx.BitwiseAnd", "onnx.BitwiseOr", "onnx.BitwiseXor",
              "onnx.BitwiseNot", "onnx.Equal", "onnx.NonZero"},
             true)
      .Default(false);
}

struct OnnxCheckUnsignedIntegersPass
    : public PassWrapper<OnnxCheckUnsignedIntegersPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OnnxCheckUnsignedIntegersPass)

  StringRef getArgument() const override {
    return "onnx-check-unsigned-integers";
  }
  StringRef getDescription() const override {
    return "Fail on an op that would compute on uint32 or uint64";
  }

  void runOnOperation() override {
    WalkResult result = getOperation().walk([](Operation *op) {
      // The second operand of CastLike only names a type.
      bool castLike = op->getName().getStringRef() == "onnx.CastLike";
      SmallVector<Type> types(
          op->getOperands()
              .take_front(castLike ? 1 : op->getNumOperands())
              .getTypes());
      llvm::append_range(types, op->getResultTypes());
      auto type = llvm::find_if(types, isWideUnsigned);
      if (type == types.end() || takesWideUnsigned(op))
        return WalkResult::advance();
      op->emitError() << "no GPU kernel for '" << op->getName()
                      << "' on element type " << getElementTypeOrSelf(*type);
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createOnnxCheckUnsignedIntegersPass() {
  return std::make_unique<OnnxCheckUnsignedIntegersPass>();
}

} // namespace mlir::hip
