/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip-insert-tensor-dumps: observes the operands and results of rocMLIR and
// custom-kernel dispatches with hip.dump_tensor. It runs after the last fusion
// and before One-Shot Bufferize, so the snapshots see the same dispatch
// boundaries that the kernels do. See docs/design/tensor-dumps.md.

#include "hip/Compiler/TensorDump.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"
#include "hip/Dialect/Transforms/TensorDumpNames.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>

namespace mlir::hip {

#define GEN_PASS_DEF_INSERTTENSORDUMPSPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

// Every hip destination-style compute op is a kernel dispatch: hip.rocmlir
// (dumped as RMT) and all the hand-written kernels (dumped as CUSTOM). New hip
// kernels are picked up through the HipDpsOp interface, with no list to
// maintain. Bookkeeping ops (alloc, loop, readback, dump_tensor, ...) are not
// destination-style, so they are never dumped.
bool isCustomKernelOp(Operation *op) {
  return isa<HipDpsOp>(op) && !isa<RocMlirOp>(op);
}

// An op inside an isolated region (a hipDNN graph outline or an unfused
// rocMLIR elementwise group) is part of a larger dispatch, not a dispatch.
bool isInsideKernelRegion(Operation *op) {
  return op->getParentOfType<HipDNNGraphOutlineOp>() ||
         op->getParentOfType<RocMlirElementwiseOp>();
}

// Whether the dump lowering can store this element type. Keep in sync with
// dumpElement() in lib/Conversion/HipToLLVM/DumpTensorLowering.cpp. A type
// outside this set (i4, f8, index, ...) would fail the lowering and break the
// whole compile, so such tensors are left out of the dump instead.
bool isDumpableTensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return false;
  Type element = tensor.getElementType();
  if (element.isF16() || element.isBF16() || element.isF32() ||
      element.isF64())
    return true;
  if (auto integer = dyn_cast<IntegerType>(element)) {
    unsigned width = integer.getWidth();
    return width == 1 || width == 8 || width == 16 || width == 32 ||
           width == 64;
  }
  return false;
}

// The !hip.context operand, which the snapshot needs for its stream.
Value findContext(Operation *op) {
  for (Value operand : op->getOperands())
    if (isa<ContextType>(operand.getType()))
      return operand;
  return {};
}

// The ONNX name the value carries, read from the strongest source still
// present in the IR.
std::pair<std::string, std::string> nameOf(Value value) {
  if (auto result = dyn_cast<OpResult>(value)) {
    Operation *def = result.getOwner();
    unsigned index = result.getResultNumber();
    if (auto names = def->getAttrOfType<ArrayAttr>("node.outputs"))
      if (names.size() == def->getNumResults() && index < names.size())
        if (auto name = dyn_cast<StringAttr>(names[index]);
            name && !name.getValue().empty())
          return {name.getValue().str(), "node_outputs_attr"};
    // A single-result op keeps one NameLoc. A multi-result op keeps one
    // NameLoc per result, in order, so the result index selects the name.
    if (def->getNumResults() == 1) {
      if (auto loc = dyn_cast<NameLoc>(def->getLoc()))
        return {loc.getName().str(), "name_location"};
    } else if (auto fused = dyn_cast<FusedLoc>(def->getLoc())) {
      ArrayRef<Location> locations = fused.getLocations();
      if (locations.size() == def->getNumResults() &&
          llvm::all_of(locations, [](Location l) { return isa<NameLoc>(l); }))
        return {cast<NameLoc>(locations[index]).getName().str(),
                "multi_result_location"};
    }
  } else if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (auto func = dyn_cast_or_null<func::FuncOp>(
            arg.getOwner()->getParentOp()))
      if (auto name = func.getArgAttrOfType<StringAttr>(arg.getArgNumber(),
                                                        "onnx.name"))
        if (!name.getValue().empty())
          return {name.getValue().str(), "func_arg_attr"};
    if (auto loc = dyn_cast<NameLoc>(arg.getLoc()))
      return {loc.getName().str(), "arg_name_location"};
  }
  return {"UNKNOWN", "unresolved"};
}

// Per-operand names of a rocMLIR dispatch, or the identities of `values` when
// the fusion did not record them (or recorded a different count).
void namesFor(Operation *op, StringRef namesAttr, StringRef sourcesAttr,
              ArrayRef<Value> values,
              SmallVectorImpl<std::pair<std::string, std::string>> &out) {
  auto names = op->getAttrOfType<ArrayAttr>(namesAttr);
  auto sources = op->getAttrOfType<ArrayAttr>(sourcesAttr);
  bool recorded = names && sources && names.size() == values.size() &&
                  sources.size() == values.size();
  for (auto [index, value] : llvm::enumerate(values)) {
    if (recorded) {
      auto name = dyn_cast<StringAttr>(names[index]);
      auto source = dyn_cast<StringAttr>(sources[index]);
      if (name && source) {
        out.push_back({name.getValue().str(), source.getValue().str()});
        continue;
      }
    }
    out.push_back(nameOf(value));
  }
}

struct InsertTensorDumpsPass
    : public impl::InsertTensorDumpsPassBase<InsertTensorDumpsPass> {
  using InsertTensorDumpsPassBase::InsertTensorDumpsPassBase;

  void runOnOperation() override {
    if (!::hip::compiler::tensorDumpRequestedAtCompile())
      return;
    func::FuncOp func = getOperation();
    if (func.isDeclaration() || func->hasAttr("rock.kernel"))
      return;

    SmallVector<Operation *> dispatches;
    func.walk([&](Operation *op) {
      if ((isa<RocMlirOp>(op) || isCustomKernelOp(op)) &&
          !isInsideKernelRegion(op))
        dispatches.push_back(op);
    });

    int ordinal = 0;
    for (Operation *op : dispatches) {
      Value ctx = findContext(op);
      if (!ctx)
        continue;
      const bool isRmt = isa<RocMlirOp>(op);
      const std::string kind = isRmt ? "RMT" : "CUSTOM";
      // A custom kernel carries its op name, so a dump of one kernel kind
      // (hip.softmax, hip.matmul_nbits, ...) can be found by name.
      std::string kernelId =
          (func.getSymName() + "_" + Twine(ordinal++)).str();
      if (!isRmt)
        kernelId += "_" + op->getName().stripDialect().str();

      // RMT keeps every operand: its name arrays are recorded per operand, so
      // dropping one would misalign them. Custom kernels are filtered to the
      // element types the lowering supports.
      SmallVector<Value> inputs;
      if (auto rocmlir = dyn_cast<RocMlirOp>(op)) {
        llvm::append_range(inputs, rocmlir.getInputs());
      } else if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
        for (Value input : dps.getDpsInputs())
          if (isDumpableTensor(input.getType()))
            inputs.push_back(input);
      }
      SmallVector<Value> outputs;
      for (Value result : op->getResults())
        if (isRmt ? isa<RankedTensorType>(result.getType())
                  : isDumpableTensor(result.getType()))
          outputs.push_back(result);

      SmallVector<std::pair<std::string, std::string>> inputNames;
      SmallVector<std::pair<std::string, std::string>> outputNames;
      if (isRmt) {
        namesFor(op, kRmtDumpInputNames, kRmtDumpInputSources, inputs,
                 inputNames);
        namesFor(op, kRmtDumpOutputNames, kRmtDumpOutputSources, outputs,
                 outputNames);
      } else {
        for (Value input : inputs)
          inputNames.push_back(nameOf(input));
        for (Value output : outputs)
          outputNames.push_back(nameOf(output));
      }

      // Inputs are snapshotted before the dispatch, so an in-place kernel
      // cannot be seen to change them. Outputs are snapshotted after it.
      OpBuilder builder(op);
      for (auto [index, input] : llvm::enumerate(inputs))
        DumpTensorOp::create(builder, op->getLoc(), ctx, input, "input", kind,
                             kernelId, static_cast<int64_t>(index),
                             inputNames[index].first,
                             inputNames[index].second);

      Operation *last = op;
      for (auto [index, output] : llvm::enumerate(outputs)) {
        builder.setInsertionPointAfter(last);
        last = DumpTensorOp::create(builder, op->getLoc(), ctx, output,
                                    "output", kind, kernelId,
                                    static_cast<int64_t>(index),
                                    outputNames[index].first,
                                    outputNames[index].second);
      }
    }
  }
};

} // namespace

std::pair<std::string, std::string> tensorSourceIdentity(Value value) {
  return nameOf(value);
}

void recordRmtDumpNames(Operation *dispatch, ArrayRef<Value> inputs,
                        ArrayRef<Value> results) {
  if (!::hip::compiler::tensorDumpRequestedAtCompile())
    return;
  MLIRContext *ctx = dispatch->getContext();
  SmallVector<Attribute> inNames, inSources, outNames, outSources;
  for (Value input : inputs) {
    auto identity = nameOf(input);
    inNames.push_back(StringAttr::get(ctx, identity.first));
    inSources.push_back(StringAttr::get(ctx, identity.second));
  }
  for (Value result : results) {
    auto identity = nameOf(result);
    outNames.push_back(StringAttr::get(ctx, identity.first));
    outSources.push_back(StringAttr::get(ctx, identity.second));
  }
  dispatch->setAttr(kRmtDumpInputNames, ArrayAttr::get(ctx, inNames));
  dispatch->setAttr(kRmtDumpInputSources, ArrayAttr::get(ctx, inSources));
  dispatch->setAttr(kRmtDumpOutputNames, ArrayAttr::get(ctx, outNames));
  dispatch->setAttr(kRmtDumpOutputSources, ArrayAttr::get(ctx, outSources));
}

void mergeRmtDumpNames(Operation *first, Operation *second,
                       unsigned secondInputIndex, Operation *merged) {
  if (!::hip::compiler::tensorDumpRequestedAtCompile())
    return;
  auto get = [](Operation *op, StringRef attr) -> ArrayAttr {
    return op->getAttrOfType<ArrayAttr>(attr);
  };
  ArrayAttr firstInNames = get(first, kRmtDumpInputNames);
  ArrayAttr firstInSources = get(first, kRmtDumpInputSources);
  ArrayAttr secondInNames = get(second, kRmtDumpInputNames);
  ArrayAttr secondInSources = get(second, kRmtDumpInputSources);
  ArrayAttr secondOutNames = get(second, kRmtDumpOutputNames);
  ArrayAttr secondOutSources = get(second, kRmtDumpOutputSources);
  if (!firstInNames || !firstInSources || !secondInNames ||
      !secondInSources || !secondOutNames || !secondOutSources)
    return;
  if (secondInputIndex >= secondInNames.size() ||
      secondInputIndex >= secondInSources.size())
    return;

  MLIRContext *ctx = merged->getContext();
  SmallVector<Attribute> inNames(firstInNames.begin(), firstInNames.end());
  SmallVector<Attribute> inSources(firstInSources.begin(),
                                   firstInSources.end());
  for (auto [index, name] : llvm::enumerate(secondInNames))
    if (index != secondInputIndex)
      inNames.push_back(name);
  for (auto [index, source] : llvm::enumerate(secondInSources))
    if (index != secondInputIndex)
      inSources.push_back(source);
  merged->setAttr(kRmtDumpInputNames, ArrayAttr::get(ctx, inNames));
  merged->setAttr(kRmtDumpInputSources, ArrayAttr::get(ctx, inSources));
  merged->setAttr(kRmtDumpOutputNames, secondOutNames);
  merged->setAttr(kRmtDumpOutputSources, secondOutSources);
}

} // namespace mlir::hip
