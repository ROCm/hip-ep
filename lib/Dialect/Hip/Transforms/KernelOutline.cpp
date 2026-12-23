/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "KernelOutline.h"
#include "QLinearPlan.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/Transforms/RocMlirAttentionRegion.h"

#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

namespace mlir::hip {

// MIGraphX gives a scalar the shape {1}, and rock-flatten-tosa-func-args
// leaves rank-1 boundaries alone. A rank-0 argument reaches
// rock.transforms_to_ptr with no coordinate to linearize (`affine_map -> ()`),
// which fails as "Transforms are not well formed"; tensor<1xT> still carries
// the single index 0.
Type promoteRankZero(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || tensorType.getRank() != 0)
    return type;
  return RankedTensorType::get({1}, tensorType.getElementType(),
                               tensorType.getEncoding());
}

bool isStaticTensor(Value v) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  return type && type.hasStaticShape();
}

bool isFusablePrologue(Operation *op) {
  return isTosaLowerableInKernel(op) || isTosaLowerableQdq(op);
}

// rocMLIR reads every kernel input through rock.transform maps, so a view on
// one becomes an index remap instead of a separate copy: a transpose next to
// a convolution folds into its input_layout / output_layout, and a reshape,
// slice, or broadcast on any input folds into that input's map.
//
// Past the anchor, rocMLIR has to invert the view to map each output element
// back to the GEMM tile that computes it. A transpose or reshape inverts; a
// broadcast does not ("cannot regularize"). A slice would compute output that
// the kernel then drops, so it stays outside too, unless the kernel computes
// that output anyway and the slice is its only reader (planEpilogue's crop).
//
// A value on the chain that something outside also reads is written out as
// one more kernel result instead of ending the chain: it is stored either way,
// and the epilogue no longer has to load it back.
bool allowsInputView(Operation *op) {
  return getFusableViewKind(op).has_value();
}

bool allowsForwardView(Operation *op) {
  std::optional<ViewKind> kind = getFusableViewKind(op);
  return kind == ViewKind::Transpose || kind == ViewKind::Reshape;
}

bool isQuantizedAnchor(Operation *op) {
  return isa<QuantConvOp, QuantMatmulOp, QLinearConvOp, QLinearMatMulOp>(op) ||
         (isa<ConvOp>(op) && isPlannedQLinear(op));
}

// A QLinearAdd's constant operand is a dequantize of inline scalars, and a
// Div's divisor a reciprocal of one.
bool isConstantScalarExpr(Value v) {
  if (isInlineScalarConstant(v))
    return true;
  Operation *def = v.getDefiningOp();
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!def || !type || type.getRank() != 0)
    return false;
  bool isDequantize = isa<DequantizeLinearOp>(def) && isTosaLowerableQdq(def);
  if (!isDequantize && !isa<ReciprocalOp>(def))
    return false;
  return llvm::all_of(
      cast<DestinationStyleOpInterface>(def).getDpsInputs(), [](Value input) {
        return isa<ContextType>(input.getType()) || isConstantScalarExpr(input);
      });
}

void collectConstantScalarExpr(Value v, SetVector<Operation *> &ops) {
  Operation *def = v.getDefiningOp();
  if (!ops.insert(def) || isInlineScalarConstant(v))
    return;
  for (Value input : cast<DestinationStyleOpInterface>(def).getDpsInputs())
    if (!isa<ContextType>(input.getType()))
      collectConstantScalarExpr(input, ops);
}

// The outlined symbol names the computation, in clone order. tensor.empty,
// reshapes, and constants are bookkeeping the kernel clones around that
// computation, so they are not part of the name.
static bool isRocMlirKernelNameOp(Operation *op) {
  return !isa<tensor::EmptyOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              arith::ConstantOp, ub::PoisonOp, ConstantOp, func::ReturnOp>(op);
}

static void collectRocMlirKernelNameOps(Operation *op,
                                        SmallVectorImpl<StringRef> &named) {
  if (auto elementwise = dyn_cast<RocMlirElementwiseOp>(op)) {
    for (Operation &inner : elementwise.getBody().front().without_terminator())
      collectRocMlirKernelNameOps(&inner, named);
    return;
  }
  // The kernel computes the region as one attention, whatever ops it holds.
  if (isa<RocMlirAttentionOp>(op))
    named.push_back("attention");
  else if (isRocMlirKernelNameOp(op))
    named.push_back(op->getName().stripDialect());
}

std::string rocMlirKernelName(ModuleOp module, ArrayRef<Operation *> ops,
                              int &counter) {
  SmallVector<StringRef> named;
  for (Operation *op : ops)
    collectRocMlirKernelNameOps(op, named);
  std::string name;
  do {
    name = "mlir";
    for (StringRef op : named) {
      name.push_back('_');
      name += op.str();
    }
    name.push_back('_');
    name += std::to_string(counter++);
  } while (SymbolTable::lookupSymbolIn(module, name));
  return name;
}

} // namespace mlir::hip
