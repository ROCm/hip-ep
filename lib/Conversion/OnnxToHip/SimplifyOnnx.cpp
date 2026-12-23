/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- SimplifyOnnx.cpp - Pre-lowering ONNX graph simplifications --------===//
//
// Implements the simplify-onnx pass. See SimplifyOnnxPass in
// include/hip/Dialect/Hip/Transforms/Passes.td for the contract.
//
// The pass is pure ONNX-dialect: no HIP-dialect dependency. It is positioned
// at the head of the pipeline (before hip-add-context-arg) so it operates in
// the original ONNX function index space, which is also what makes it
// straightforward to reuse from any other frontend.
//
// Adding a new simplifier
// -----------------------
// 1. Write a `static void simplify<Op>(mlir::func::FuncOp)` helper in the
//    anonymous namespace below. Its job is to rewrite the op locally and
//    drop only its own operand uses; the shared dead-function-argument
//    sweep at the bottom of runOnOperation handles arg-erasure.
// 2. Call it from `SimplifyOnnxPass::runOnOperation` between the
//    live-before-rewrite snapshot and the dead-arg sweep.
// 3. Add a LIT test under test/lit/Conversion/onnx-to-hip/ exercising
//    the new rewrite via `hip-mlir-opt --simplify-onnx`.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "simplify-onnx"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_SIMPLIFYONNXPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Per-op simplifiers
//===----------------------------------------------------------------------===//

// onnx.CastLike -> onnx.Cast.
//
// CastLike's second operand is a *type donor* whose data is never read; the
// target dtype is fully encoded in the result type. We rewrite to a plain
// onnx.Cast (the shared CastConversion pattern in convert-onnx-to-hip derives
// the target ONNX dtype enum from the result type, so no `to` attribute is
// required here). Identity casts -- where the input and result element types
// already match -- short-circuit by forwarding the input directly.
static void simplifyCastLike(mlir::func::FuncOp funcOp) {
  llvm::SmallVector<mlir::Operation *> castLikeOps;
  funcOp.walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == "onnx.CastLike")
      castLikeOps.push_back(op);
  });

  for (mlir::Operation *op : castLikeOps) {
    if (op->getNumOperands() < 2 || op->getNumResults() < 1)
      continue;
    mlir::Value input = op->getOperand(0);
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!resultType)
      continue;

    // The importer marks a BOOL donor with `to = i1`. BOOL is stored as ui8, so
    // such a cast is not an identity on a ui8 input: it computes `x != 0`.
    auto toAttr = op->getAttrOfType<mlir::TypeAttr>("to");
    bool toBool = toAttr && toAttr.getValue().isInteger(1);

    // Identity short-circuit.
    if (!toBool && inputType &&
        inputType.getElementType() == resultType.getElementType()) {
      op->getResult(0).replaceAllUsesWith(input);
      op->erase();
      continue;
    }

    mlir::OpBuilder builder(op);
    mlir::OperationState state(op->getLoc(), "onnx.Cast");
    state.addOperands({input});
    state.addTypes({resultType});
    if (auto nodeName = op->getAttrOfType<mlir::StringAttr>("onnx_node_name"))
      state.addAttribute("onnx_node_name", nodeName);
    if (toBool)
      state.addAttribute("to", toAttr);
    mlir::Operation *castOp = builder.create(state);
    op->getResult(0).replaceAllUsesWith(castOp->getResult(0));
    op->erase();
  }
}

// f64 -> f32 demotion.
//
// The runtime has f32 <-> f64 (and bf16 <-> f64) casts, but lacks f16 <-> f64
// casts and f64 kernels for most ops. Double precision is also rarely
// meaningful for compute that sits inside an f32/f16 graph: the typical
// producer is a mixed-precision normalization that casts to double, reduces,
// and casts back. Demoting keeps the whole region on f32 kernels that exist
// and are faster.
//
// Scope is deliberately per function and all-or-nothing: a function is
// rewritten only when its own signature has no f64 tensor, every op that
// touches f64 is a plain onnx op without regions, and every f64 onnx.Constant
// carries an inline dense payload. Otherwise the function is left as imported,
// so no caller/callee or producer/consumer type mismatch can be introduced.
static bool isF64Tensor(mlir::Type type) {
  auto tensor = mlir::dyn_cast<mlir::TensorType>(type);
  return tensor && tensor.getElementType().isF64();
}

static mlir::Type demoteTensorType(mlir::Type type) {
  if (!isF64Tensor(type))
    return type;
  mlir::Type f32 = mlir::Float32Type::get(type.getContext());
  if (auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type))
    return ranked.clone(f32);
  return mlir::UnrankedTensorType::get(f32);
}

static bool touchesF64(mlir::Operation *op) {
  return llvm::any_of(op->getOperandTypes(), isF64Tensor) ||
         llvm::any_of(op->getResultTypes(), isF64Tensor);
}

// Block arguments of every region directly owned by `op`. Non-entry blocks in
// a function body are not visited as operations by walk(), so each owning op
// must be checked explicitly.
static bool hasF64BlockArg(mlir::Operation *op) {
  for (mlir::Region &region : op->getRegions())
    for (mlir::Block &block : region)
      if (llvm::any_of(block.getArgumentTypes(), isF64Tensor))
        return true;
  return false;
}

static bool hasIntegerElement(mlir::TypeRange types, unsigned minWidth = 1) {
  return llvm::any_of(types, [&](mlir::Type type) {
    auto tensor = mlir::dyn_cast<mlir::TensorType>(type);
    auto intType =
        tensor ? mlir::dyn_cast<mlir::IntegerType>(tensor.getElementType())
               : nullptr;
    return intType && intType.getWidth() >= minWidth;
  });
}

// A finite nonzero f64 that becomes infinite or zero in f32, e.g. the f64
// lowest value used as a mask fill, or a 1e-300 epsilon.
static bool leavesF32Range(const llvm::APFloat &value) {
  if (!value.isFiniteNonZero())
    return false;
  llvm::APFloat narrowed = value;
  bool losesInfo = false;
  narrowed.convert(llvm::APFloat::IEEEsingle(),
                   llvm::APFloat::rmNearestTiesToEven, &losesInfo);
  return narrowed.isInfinity() || narrowed.isZero();
}

static bool hasF64AttrOutsideF32Range(mlir::Operation *op) {
  for (mlir::NamedAttribute named : op->getAttrs()) {
    auto dense = mlir::dyn_cast<mlir::DenseFPElementsAttr>(named.getValue());
    if (!dense || !dense.getElementType().isF64())
      continue;
    if (dense.isSplat()
            ? leavesF32Range(dense.getSplatValue<llvm::APFloat>())
            : llvm::any_of(dense.getValues<llvm::APFloat>(), leavesF32Range))
      return true;
  }
  return false;
}

// Shape and Size results depend only on tensor dimensions, which demotion does
// not change, so an f64 input to them does not make demotion unsafe.
static bool isShapeOnly(llvm::StringRef opName) {
  return opName == "onnx.Shape" || opName == "onnx.Size";
}

// Elementwise ops whose output jumps at integer or zero boundaries; f32
// rounding before the op can flip the result even though the output is float.
static bool isBoundarySensitiveOp(llvm::StringRef opName) {
  return opName == "onnx.Floor" || opName == "onnx.Ceil" ||
         opName == "onnx.Round" || opName == "onnx.Sign";
}

static bool isExactF32Value(const llvm::APFloat &value) {
  if (!value.isFinite())
    return false;
  llvm::APFloat narrowed = value;
  bool losesInfo = false;
  narrowed.convert(llvm::APFloat::IEEEsingle(),
                   llvm::APFloat::rmNearestTiesToEven, &losesInfo);
  return !losesInfo;
}

static bool isExactF32Constant(mlir::Value v) {
  mlir::Operation *def = v.getDefiningOp();
  if (!def || def->getName().getStringRef() != "onnx.Constant")
    return false;
  auto dense =
      mlir::dyn_cast_or_null<mlir::DenseFPElementsAttr>(def->getAttr("value"));
  if (!dense || !dense.getElementType().isF64())
    return false;
  return dense.isSplat()
             ? isExactF32Value(dense.getSplatValue<llvm::APFloat>())
             : llvm::all_of(dense.getValues<llvm::APFloat>(), isExactF32Value);
}

static bool isCastFromF16(mlir::Value v) {
  mlir::Operation *def = v.getDefiningOp();
  if (!def || def->getName().getStringRef() != "onnx.Cast" ||
      def->getNumOperands() < 1)
    return false;
  auto inTy = mlir::dyn_cast<mlir::TensorType>(def->getOperand(0).getType());
  return inTy && inTy.getElementType().isF16();
}

static bool isValuePreservingOp(llvm::StringRef opName) {
  return opName == "onnx.Identity" || opName == "onnx.Reshape" ||
         opName == "onnx.Transpose" || opName == "onnx.Squeeze" ||
         opName == "onnx.Unsqueeze" || opName == "onnx.Flatten" ||
         opName == "onnx.Slice" || opName == "onnx.Gather" ||
         opName == "onnx.GatherND" || opName == "onnx.GatherElements" ||
         opName == "onnx.Concat" || opName == "onnx.Split" ||
         opName == "onnx.Expand" || opName == "onnx.Tile" ||
         opName == "onnx.Pad" || opName == "onnx.Clip" ||
         opName == "onnx.Min" || opName == "onnx.Max" ||
         opName == "onnx.Where" || opName == "onnx.Neg" || opName == "onnx.Abs";
}

// HEURISTIC, not a proof. True when an f64 SSA value's inputs look safe to
// demote to f32: value-preserving ops of safe inputs, f16/f32/narrow-int casts,
// and f32-exact constants. Used to allow non-arithmetic consumers (ArgMax,
// TopK, NonZero, comparisons, casts, etc.) whose output would otherwise be
// sensitive to f32 rounding.
static bool inputsLookF32Safe(mlir::Value v,
                              llvm::DenseMap<mlir::Value, bool> &memo,
                              bool allowArithmeticHeuristic) {
  if (!isF64Tensor(v.getType()))
    return true;
  if (auto it = memo.find(v); it != memo.end())
    return it->second;
  // Insert false first to break any hypothetical cycle.
  memo[v] = false;

  mlir::Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  llvm::StringRef name = def->getName().getStringRef();

  bool exact = false;
  if (name == "onnx.Cast" && def->getNumOperands() >= 1) {
    if (auto inTy =
            mlir::dyn_cast<mlir::TensorType>(def->getOperand(0).getType())) {
      mlir::Type elem = inTy.getElementType();
      if (elem.isF16() || elem.isBF16() || elem.isF32())
        exact = true;
      else if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(elem))
        exact = intTy.getWidth() <= 24;
    }
  } else if (name == "onnx.Constant") {
    exact = isExactF32Constant(v);
  } else if (isValuePreservingOp(name)) {
    exact = llvm::all_of(def->getOperands(), [&](mlir::Value operand) {
      return inputsLookF32Safe(operand, memo, allowArithmeticHeuristic);
    });
  } else if (allowArithmeticHeuristic && def->getNumOperands() >= 1) {
    // Any other op, e.g. the mask offset Add(f16 cast, [-500, 0, 0, 0]) on
    // samdec: each f64 operand must be an f16 cast or an f32-exact constant.
    // Heuristic: the result is not checked, see the comment above.
    exact = llvm::all_of(def->getOperands(), [&](mlir::Value operand) {
      return !isF64Tensor(operand.getType()) || isCastFromF16(operand) ||
             isExactF32Constant(operand);
    });
  }

  memo[v] = exact;
  return exact;
}

static bool allF64OperandsLookF32Safe(mlir::Operation *op,
                                      llvm::DenseMap<mlir::Value, bool> &memo,
                                      bool allowArithmeticHeuristic) {
  return llvm::all_of(op->getOperands(), [&](mlir::Value operand) {
    return inputsLookF32Safe(operand, memo, allowArithmeticHeuristic);
  });
}

static bool canDemoteF64(mlir::func::FuncOp funcOp) {
  mlir::FunctionType sig = funcOp.getFunctionType();
  if (llvm::any_of(sig.getInputs(), isF64Tensor) ||
      llvm::any_of(sig.getResults(), isF64Tensor))
    return false;

  // Unreachable blocks are still verified IR, so an f64 block argument there
  // would be left behind as an f64 operand of a retyped f32 op.
  if (hasF64BlockArg(funcOp.getOperation()))
    return false;

  bool sawF64 = false;
  bool blocked = false;
  llvm::DenseMap<mlir::Value, bool> exactMemo;
  llvm::DenseMap<mlir::Value, bool> f32SafeMemo;
  funcOp.walk([&](mlir::Operation *op) {
    if (op == funcOp.getOperation())
      return;
    if (hasF64BlockArg(op))
      blocked = true;
    if (!touchesF64(op))
      return;
    sawF64 = true;
    llvm::StringRef opName = op->getName().getStringRef();
    if (!opName.starts_with("onnx.") || op->getNumRegions() != 0)
      blocked = true;
    // Range, Mod, and Resize (via f64 scales -> floor(dim * scale)) can
    // diverge in f32 or change output extents even on exact f32 inputs.
    if (opName == "onnx.Range" || opName == "onnx.Mod" ||
        opName == "onnx.Resize")
      blocked = true;
    if (isBoundarySensitiveOp(opName) &&
        !allF64OperandsLookF32Safe(op, exactMemo,
                                   /*allowArithmeticHeuristic=*/false))
      blocked = true;
    // Rounding to f32 can change an integer or BOOL result even when the f64
    // values are distinct: a cast can cross an integer boundary (1.99999999
    // becomes 2.0), a comparison of 16777216 and 16777217 becomes equal, and a
    // tiny nonzero constant underflows to 0 before NonZero, ArgMax or a BOOL
    // mask. Keep such functions at f64 unless all f64 operands are proven
    // exact in f32.
    if (hasIntegerElement(op->getResultTypes()) && !isShapeOnly(opName) &&
        !allF64OperandsLookF32Safe(op, f32SafeMemo,
                                   /*allowArithmeticHeuristic=*/true))
      blocked = true;
    // Only casts to a float type may be demoted, unless the f64 input is
    // already exact in f32.
    if (opName == "onnx.Cast" &&
        llvm::any_of(op->getOperandTypes(), isF64Tensor) &&
        !allF64OperandsLookF32Safe(op, exactMemo,
                                   /*allowArithmeticHeuristic=*/false)) {
      auto to = op->getAttrOfType<mlir::IntegerAttr>("to");
      auto toType = op->getAttrOfType<mlir::TypeAttr>("to");
      // ONNX TensorProto::FLOAT, FLOAT16, DOUBLE and BFLOAT16.
      static constexpr int64_t kOnnxFloatTargets[] = {1, 10, 11, 16};
      bool hasIntTarget =
          (to && !llvm::is_contained(kOnnxFloatTargets, to.getInt())) ||
          (toType && !mlir::isa<mlir::FloatType>(toType.getValue()));
      if (hasIntTarget)
        blocked = true;
    }
    // f32 holds every integer only up to 2^24, so a cast from a wider integer
    // type to f64 would lose exactness once demoted.
    if (op->getName().getStringRef() == "onnx.Cast" &&
        hasIntegerElement(op->getOperandTypes(), /*minWidth=*/25))
      blocked = true;
    if (hasF64AttrOutsideF32Range(op))
      blocked = true;
    if (op->getName().getStringRef() == "onnx.Constant" &&
        !mlir::isa_and_nonnull<mlir::DenseFPElementsAttr>(op->getAttr("value")))
      blocked = true;
  });
  return sawF64 && !blocked;
}

static mlir::Attribute demoteAttr(mlir::Attribute attr) {
  if (auto dense = mlir::dyn_cast<mlir::DenseFPElementsAttr>(attr)) {
    if (!dense.getElementType().isF64())
      return attr;
    mlir::Type f32 = mlir::Float32Type::get(attr.getContext());
    return dense.mapValues(f32, [](const llvm::APFloat &value) {
      llvm::APFloat narrowed = value;
      bool losesInfo = false;
      narrowed.convert(llvm::APFloat::IEEEsingle(),
                       llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      return narrowed.bitcastToAPInt();
    });
  }
  if (auto typeAttr = mlir::dyn_cast<mlir::TypeAttr>(attr)) {
    mlir::Type type = typeAttr.getValue();
    if (type.isF64())
      return mlir::TypeAttr::get(mlir::Float32Type::get(attr.getContext()));
    if (isF64Tensor(type))
      return mlir::TypeAttr::get(demoteTensorType(type));
  }
  return attr;
}

static void demoteF64ToF32(mlir::func::FuncOp funcOp) {
  if (!canDemoteF64(funcOp))
    return;

  // ONNX TensorProto::DataType values for FLOAT and DOUBLE; ops carry the
  // target dtype as an integer attribute named `to` or `dtype`.
  constexpr int64_t kOnnxDouble = 11;
  constexpr int64_t kOnnxFloat = 1;

  // Snapshot first: retyping a producer changes what its consumers' operand
  // types look like, so classifying while rewriting would miss casts.
  llvm::SmallVector<mlir::Operation *> f64Ops;
  funcOp.walk([&](mlir::Operation *op) {
    if (op != funcOp.getOperation() && touchesF64(op))
      f64Ops.push_back(op);
  });

  llvm::SmallVector<mlir::Operation *> casts;
  for (mlir::Operation *op : f64Ops) {
    for (mlir::OpResult result : op->getResults())
      result.setType(demoteTensorType(result.getType()));
    for (mlir::NamedAttribute named : op->getAttrs()) {
      mlir::Attribute demoted = demoteAttr(named.getValue());
      if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(named.getValue());
          intAttr && intAttr.getInt() == kOnnxDouble &&
          (named.getName() == "to" || named.getName() == "dtype"))
        demoted = mlir::IntegerAttr::get(intAttr.getType(), kOnnxFloat);
      if (demoted != named.getValue())
        op->setAttr(named.getName(), demoted);
    }
    if (op->getName().getStringRef() == "onnx.Cast")
      casts.push_back(op);
  }

  // A cast between f32 and f64 is now an f32 -> f32 identity.
  for (mlir::Operation *cast : casts) {
    if (cast->getNumOperands() != 1 || cast->getNumResults() != 1 ||
        cast->getOperand(0).getType() != cast->getResult(0).getType())
      continue;
    cast->getResult(0).replaceAllUsesWith(cast->getOperand(0));
    cast->erase();
  }

  if (!f64Ops.empty())
    llvm::errs() << "simplify-onnx: demoted " << f64Ops.size()
                 << " f64 ops to f32 in @" << funcOp.getName() << "\n";
}

//===----------------------------------------------------------------------===//
// Shared dead-function-argument sweep
//===----------------------------------------------------------------------===//

// Drop function arguments that were live BEFORE the simplifiers ran and are
// now use-empty (i.e. their last use was eliminated by one of the rewrites
// above). Arguments that were already dead in the input IR are left here.
// Callers of runOnOperation skip functions that have call sites, since erasing
// an argument would break the func.call operands that still pass it.
// convert-onnx-to-hip drops unread @main_graph arguments when it records the
// runtime input list, which is the list the EP actually passes.
//
// Because this pass runs BEFORE hip-add-context-arg, no `!hip.context`
// argument is ever present here -- the dead-arg sweep doesn't need a
// dialect-specific "skip arg N" guard.
static mlir::LogicalResult
dropArgsKilledBySimplifiers(mlir::func::FuncOp funcOp,
                            llvm::ArrayRef<bool> wasLiveBeforeRewrite) {
  llvm::BitVector argsToErase(funcOp.getNumArguments());
  for (unsigned i : llvm::seq<unsigned>(0u, funcOp.getNumArguments())) {
    if (wasLiveBeforeRewrite[i] && funcOp.getArgument(i).use_empty())
      argsToErase.set(i);
  }
  if (argsToErase.any() && mlir::failed(funcOp.eraseArguments(argsToErase)))
    return funcOp.emitError(
        "failed to drop dead function arguments after simplify-onnx");
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct SimplifyOnnxPass : public impl::SimplifyOnnxPassBase<SimplifyOnnxPass> {
  using impl::SimplifyOnnxPassBase<SimplifyOnnxPass>::SimplifyOnnxPassBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    for (auto funcOp : module.getOps<mlir::func::FuncOp>()) {
      if (funcOp.isDeclaration())
        continue;

      // Snapshot which function arguments were live BEFORE any simplifier
      // ran, so we never silently drop an arg that was already dead in the
      // input IR.
      llvm::SmallVector<bool> wasLiveBeforeRewrite(funcOp.getNumArguments(),
                                                   false);
      for (unsigned i : llvm::seq<unsigned>(0u, funcOp.getNumArguments()))
        wasLiveBeforeRewrite[i] = !funcOp.getArgument(i).use_empty();

      // ===== Per-op simplifiers (add new ones here; one line per op) =====
      simplifyCastLike(funcOp);
      if (demoteF64)
        demoteF64ToF32(funcOp);
      // simplifyEyeLike(funcOp);
      // simplifyRandomNormalLike(funcOp);

      // A function with call sites keeps its signature: each func.call still
      // passes the original operands, so erasing an argument here would leave
      // the call with a mismatched operand count.
      std::optional<mlir::SymbolTable::UseRange> uses =
          mlir::SymbolTable::getSymbolUses(funcOp.getOperation(), module);
      if (!uses || !uses->empty())
        continue;

      if (mlir::failed(
              dropArgsKilledBySimplifiers(funcOp, wasLiveBeforeRewrite)))
        return signalPassFailure();
    }
  }
};

} // namespace

} // namespace hip
} // namespace mlir
