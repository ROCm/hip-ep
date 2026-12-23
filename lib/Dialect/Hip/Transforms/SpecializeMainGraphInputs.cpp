/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- SpecializeMainGraphInputs.cpp - Static-shape compile of a model ----===//
//
// Three passes for compiling a model with dynamic input dims for one static
// shape (see "Input-shape specialization" in
// docs/design/compilation-options.md):
//   hip-specialize-main-graph-inputs  fixes the @main_graph argument types;
//   hip-refine-static-reshapes        gives constant-shape reshapes a static
//                                     result once the conversion has run;
//   hip-report-residual-dynamic       counts the convolutions and matrix
//                                     products still left dynamic.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/debug_log.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>

namespace mlir::hip {
#define GEN_PASS_DEF_SPECIALIZEMAINGRAPHINPUTSPASS
#define GEN_PASS_DEF_REFINESTATICRESHAPESPASS
#define GEN_PASS_DEF_REPORTRESIDUALDYNAMICPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// `<name>:<d0>x<d1>x...`. The name is everything before the last ':' (ONNX
/// names such as `onnx::Reshape_0` contain colons; the dims never do).
struct InputShapeSpec {
  std::string name;
  SmallVector<int64_t> dims;
};

std::optional<InputShapeSpec> parseInputShape(StringRef text) {
  size_t colon = text.rfind(':');
  if (colon == StringRef::npos || colon == 0)
    return std::nullopt;
  InputShapeSpec spec;
  spec.name = text.take_front(colon).str();
  SmallVector<StringRef> parts;
  text.drop_front(colon + 1).split(parts, 'x');
  for (StringRef part : parts) {
    int64_t dim = 0;
    if (part.getAsInteger(10, dim) || dim < 1)
      return std::nullopt;
    spec.dims.push_back(dim);
  }
  return spec;
}

struct SpecializeMainGraphInputsPass
    : impl::SpecializeMainGraphInputsPassBase<SpecializeMainGraphInputsPass> {
  using Base::Base;

  void runOnOperation() override {
    if (inputShapes.empty())
      return;
    ModuleOp module = getOperation();
    auto mainFunc = module.lookupSymbol<func::FuncOp>("main_graph");
    if (!mainFunc || mainFunc.isExternal()) {
      module.emitError("hip-specialize-main-graph-inputs: no @main_graph");
      return signalPassFailure();
    }

    // Check every entry before touching the IR, so a failure leaves it as it
    // was.
    SmallVector<std::pair<unsigned, RankedTensorType>> updates;
    std::string tag = "model";
    if (auto sym =
            module->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      if (!sym.getValue().empty())
        tag = sym.getValue().str();
    for (const std::string &text : inputShapes) {
      std::optional<InputShapeSpec> spec = parseInputShape(text);
      if (!spec) {
        mainFunc.emitError("hip-specialize-main-graph-inputs: malformed "
                           "input shape '")
            << text << "', expected <name>:<d0>x<d1>x... with sizes >= 1";
        return signalPassFailure();
      }
      std::optional<unsigned> argIdx;
      for (unsigned i = 0; i < mainFunc.getNumArguments(); ++i) {
        auto name = mainFunc.getArgAttrOfType<StringAttr>(i, "onnx.name");
        if (name && name.getValue() == spec->name)
          argIdx = i;
      }
      if (!argIdx) {
        mainFunc.emitError("hip-specialize-main-graph-inputs: no input named '")
            << spec->name << "'";
        return signalPassFailure();
      }
      auto type =
          dyn_cast<RankedTensorType>(mainFunc.getArgument(*argIdx).getType());
      if (!type || type.getRank() != static_cast<int64_t>(spec->dims.size())) {
        mainFunc.emitError("hip-specialize-main-graph-inputs: input '")
            << spec->name << "' is " << mainFunc.getArgument(*argIdx).getType()
            << ", not of rank " << spec->dims.size();
        return signalPassFailure();
      }
      for (auto [have, want] : llvm::zip_equal(type.getShape(), spec->dims)) {
        if (!ShapedType::isDynamic(have) && have != want) {
          mainFunc.emitError("hip-specialize-main-graph-inputs: input '")
              << spec->name << "' is " << type << ", which does not match "
              << text;
          return signalPassFailure();
        }
      }
      updates.emplace_back(*argIdx, type.clone(spec->dims));
      tag += "_";
      llvm::raw_string_ostream os(tag);
      llvm::interleave(spec->dims, os, "x");
    }

    OpBuilder builder = OpBuilder::atBlockBegin(&mainFunc.getBody().front());
    for (auto [argIdx, newType] : updates) {
      BlockArgument arg = mainFunc.getArgument(argIdx);
      Type oldType = arg.getType();
      if (oldType == newType)
        continue;
      arg.setType(newType);
      auto cast = tensor::CastOp::create(builder, arg.getLoc(), oldType, arg)
                      .getResult();
      arg.replaceAllUsesExcept(cast, cast.getDefiningOp());
    }
    mainFunc.setType(
        builder.getFunctionType(mainFunc.getBody().front().getArgumentTypes(),
                                mainFunc.getFunctionType().getResults()));
    module->setAttr(SymbolTable::getSymbolAttrName(),
                    builder.getStringAttr(tag));
  }
};

/// The static shape a constant shape operand gives, or nullopt when an entry
/// is unknown or negative.
std::optional<SmallVector<int64_t>> constantShape(Value shape) {
  SmallVector<int64_t> dims;
  DenseIntElementsAttr attr;
  if (matchPattern(shape, m_Constant(&attr))) {
    for (const APInt &v : attr.getValues<APInt>())
      dims.push_back(v.getSExtValue());
  } else if (auto from = shape.getDefiningOp<tensor::FromElementsOp>()) {
    for (Value element : from.getElements()) {
      std::optional<int64_t> v = getConstantIntValue(element);
      if (!v)
        return std::nullopt;
      dims.push_back(*v);
    }
  } else {
    return std::nullopt;
  }
  if (llvm::any_of(dims, [](int64_t d) { return d < 0; }))
    return std::nullopt;
  return dims;
}

// Before:
//   %c = arith.constant dense<[4, 2048]> : tensor<2xi64>
//   %r = tensor.reshape %src(%c) : (tensor<4x32x64xf32>, tensor<2xi64>)
//                                  -> tensor<?x2048xf32>
//   use(%r)
// After:
//   %c = arith.constant dense<[4, 2048]> : tensor<2xi64>
//   %r = tensor.reshape %src(%c) : (tensor<4x32x64xf32>, tensor<2xi64>)
//                                  -> tensor<4x2048xf32>
//   %cast = tensor.cast %r : tensor<4x2048xf32> to tensor<?x2048xf32>
//   use(%cast)
struct RefineStaticReshapesPass
    : impl::RefineStaticReshapesPassBase<RefineStaticReshapesPass> {
  void runOnOperation() override {
    getOperation().walk([](tensor::ReshapeOp reshape) {
      auto oldType = dyn_cast<RankedTensorType>(reshape.getResult().getType());
      if (!oldType || oldType.hasStaticShape())
        return;
      std::optional<SmallVector<int64_t>> dims =
          constantShape(reshape.getShape());
      if (!dims || dims->size() != static_cast<size_t>(oldType.getRank()))
        return;
      // An existing static extent must agree, and a static source must have
      // the same element count (tensor.reshape's verifier).
      for (auto [have, want] : llvm::zip_equal(oldType.getShape(), *dims))
        if (!ShapedType::isDynamic(have) && have != want)
          return;
      RankedTensorType newType = oldType.clone(*dims);
      auto source = dyn_cast<RankedTensorType>(reshape.getSource().getType());
      if (source && source.hasStaticShape() &&
          source.getNumElements() != newType.getNumElements())
        return;
      Value result = reshape.getResult();
      result.setType(newType);
      OpBuilder builder(reshape->getContext());
      builder.setInsertionPointAfter(reshape);
      auto cast =
          tensor::CastOp::create(builder, reshape.getLoc(), oldType, result);
      result.replaceAllUsesExcept(cast.getResult(), cast);
    });
  }
};

bool isStaticTensor(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  return !shaped || shaped.hasStaticShape();
}

struct ReportResidualDynamicPass
    : impl::ReportResidualDynamicPassBase<ReportResidualDynamicPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto mainFunc = module.lookupSymbol<func::FuncOp>("main_graph");
    int64_t count = 0;
    std::string first;
    llvm::raw_string_ostream firstOs(first);
    if (mainFunc) {
      mainFunc.walk([&](Operation *op) {
        if (!isa<ConvOp, ConvTransposeOp, GemmOp, MatmulOp, QConvOp,
                 QLinearConvOp, QuantConvOp, QMatMulOp, QGemmOp,
                 QLinearMatMulOp, QuantMatmulOp>(op))
          return;
        if (llvm::all_of(op->getOperandTypes(), isStaticTensor) &&
            llvm::all_of(op->getResultTypes(), isStaticTensor))
          return;
        if (count++ < 3)
          firstOs << " " << op->getName() << "@" << op->getLoc();
      });
    }
    module->setAttr(
        "hip.residual_dynamic",
        IntegerAttr::get(IntegerType::get(&getContext(), 64), count));
    // A diagnostic for compile logs, not for every session's stderr.
    if (hipdnn_ep_timing_enabled() || hipdnn_ep_debug_enabled()) {
      llvm::errs() << "[hip-specialize] residual_dynamic=" << count;
      if (count)
        llvm::errs() << " first:" << first;
      llvm::errs() << "\n";
    }
  }
};

} // namespace
} // namespace mlir::hip
