/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- OnnxFp16Compute.cpp - opt-in fp16 compute for fp32 ONNX graphs -----===//
//
// Implements the onnx-fp16-compute pass. See OnnxFp16ComputePass in
// include/hip/Dialect/Hip/Transforms/Passes.td for the contract.
//
// Pure ONNX dialect (ops are matched by name, like simplify-onnx), so it runs
// at the head of the pipeline before the HIP conversion.
//
// One forward sweep over the top-level ops of each function, in program order:
//   * anchors (Conv, ConvTranspose, MatMul, Gemm) always run in f16: their
//     activations are cast to f16, constant weights are folded to f16 constants
//     at compile time, and the result is retyped to f16;
//   * fp16-safe pointwise / layout ops follow into f16 only when one of their
//     operands is already f16, so a chain of such ops keeps its activations in
//     f16 and no cast pair is ever emitted between them;
//   * every other op (Softmax, norms, reductions, Erf, unknown ops, control
//   flow,
//     the function return) is an island: an f16 operand is cast back to f32
//     in front of it, once per value.
// A value is therefore cast down at most once and back up at most once, and
// graph inputs and outputs stay f32.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Threading.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#define DEBUG_TYPE "onnx-fp16-compute"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_ONNXFP16COMPUTEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// Ops that always compute in f16.
constexpr llvm::StringLiteral kAnchors[] = {"onnx.Conv", "onnx.ConvTranspose",
                                            "onnx.MatMul", "onnx.Gemm"};

// Pointwise and layout ops whose f16 lowering exists and whose result is not
// sensitive to f16 accumulation. They join an f16 region, never start one.
// Softmax, LayerNormalization, the Reduce* family, Sqrt, Pow, Exp, Erf and
// Div by an activation are deliberately absent: they stay f32 islands.
constexpr llvm::StringLiteral kPointwise[] = {
    "onnx.Relu",
    "onnx.LeakyRelu",
    "onnx.Sigmoid",
    "onnx.Clip",
    "onnx.HardSigmoid",
    "onnx.Neg",
    "onnx.Add",
    "onnx.Sub",
    "onnx.Mul",
    "onnx.Div", // only by a constant, see canJoin
    "onnx.Transpose",
    "onnx.Reshape",
    "onnx.Squeeze",
    "onnx.Unsqueeze",
    "onnx.Flatten",
    "onnx.Concat",
    "onnx.Slice",
    "onnx.Split",
    "onnx.Pad",
    "onnx.Identity",
    "onnx.MaxPool",
    "onnx.AveragePool",
    "onnx.GlobalAveragePool",
    "onnx.Resize",
    "onnx.BatchNormalization", // constant parameters only, see canJoin
};

// Pure layout ops. One whose result only feeds anchors (through more of these)
// is converted even when its operand is f32, so the cast to f16 lands before it
// and the siblings that reshape one tensor (the Q, K and V projections) share
// that one cast.
constexpr llvm::StringLiteral kLayout[] = {"onnx.Reshape", "onnx.Transpose",
                                           "onnx.Squeeze", "onnx.Unsqueeze",
                                           "onnx.Flatten", "onnx.Identity"};

// Ops that only read the shape of their operand: an f16 operand is left as is.
constexpr llvm::StringLiteral kShapeReaders[] = {"onnx.Shape", "onnx.Size"};

// Any quantization op makes the whole module off limits: the int8 path must
// not change.
bool isQuantOp(llvm::StringRef name) {
  return name.contains("Quant") || name.contains("QLinear") ||
         name.contains("Integer");
}

bool isHalfType(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type))
    type = shaped.getElementType();
  return type.isF16() || type.isBF16();
}

// f32 -> f16 for every element, round to nearest even. False when a finite
// element does not fit in f16 (it would become inf and change the model).
bool floatsToHalf(const float *src, size_t n, uint16_t *dst, MLIRContext *ctx) {
  constexpr size_t kChunk = 1 << 16;
  std::atomic<bool> fits{true};
  mlir::parallelFor(ctx, 0, (n + kChunk - 1) / kChunk, [&](size_t chunk) {
    const size_t end = std::min(n, (chunk + 1) * kChunk);
    for (size_t i = chunk * kChunk; i < end; ++i) {
      llvm::APFloat value(src[i]);
      bool losesInfo;
      llvm::APFloat::opStatus status =
          value.convert(llvm::APFloat::IEEEhalf(),
                        llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      if (status & llvm::APFloat::opOverflow)
        fits.store(false, std::memory_order_relaxed);
      dst[i] = static_cast<uint16_t>(value.bitcastToAPInt().getZExtValue());
    }
  });
  return fits.load();
}

class FuncConverter {
public:
  explicit FuncConverter(func::FuncOp func)
      : func(func), ctx(func.getContext()), f16(Float16Type::get(ctx)),
        f32(Float32Type::get(ctx)) {}

  void run() {
    if (!func.getBody().hasOneBlock())
      return;
    llvm::SmallVector<Operation *> ops;
    for (Operation &op : func.getBody().front())
      ops.push_back(&op);
    for (Operation *op : ops)
      visit(op);
    for (Operation *constOp : replacedConstants)
      if (constOp->use_empty())
        constOp->erase();
  }

private:
  func::FuncOp func;
  MLIRContext *ctx;
  Type f16, f32;
  // f16 form of an f32 value: a cast, or the folded constant.
  llvm::DenseMap<Value, Value> halfOf;
  // f32 form of an f16 value.
  llvm::DenseMap<Value, Value> floatOf;
  // Folded constant data, or nullopt when it cannot be folded.
  llvm::DenseMap<Value, std::optional<DenseElementsAttr>> constData;
  llvm::SmallVector<Operation *> replacedConstants;
  // wantsHalf memo.
  llvm::DenseMap<Value, bool> wanted;

  static bool isTensorOf(Type type, Type elt) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.getElementType() == elt;
  }

  RankedTensorType withElement(Type type, Type elt) {
    auto tensor = cast<RankedTensorType>(type);
    return RankedTensorType::get(tensor.getShape(), elt, tensor.getEncoding());
  }

  // The constant's data as f16, or nullopt when \p v is not a constant f32
  // tensor this pass can read, or a value overflows f16.
  std::optional<DenseElementsAttr> foldConstant(Value v) {
    auto it = constData.find(v);
    if (it != constData.end())
      return it->second;
    return constData[v] = readConstant(v);
  }

  std::optional<DenseElementsAttr> readConstant(Value v) {
    Operation *def = v.getDefiningOp();
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!def || def->getName().getStringRef() != "onnx.Constant" || !type ||
        !type.getElementType().isF32() || !type.hasStaticShape())
      return std::nullopt;
    const int64_t numel = type.getNumElements();
    std::vector<uint16_t> half;
    auto fold = [&](const float *src, size_t n) {
      half.resize(n);
      return floatsToHalf(src, n, half.data(), ctx);
    };
    bool ok = false;
    if (auto value = def->getAttrOfType<DenseElementsAttr>("value")) {
      if (value.isSplat()) {
        float one = value.getSplatValue<APFloat>().convertToFloat();
        ok = fold(&one, 1);
      } else {
        llvm::ArrayRef<char> raw = value.getRawData();
        if (static_cast<int64_t>(raw.size()) != numel * 4)
          return std::nullopt;
        ok = fold(reinterpret_cast<const float *>(raw.data()), numel);
      }
    } else if (auto loc = def->getAttrOfType<StringAttr>("location")) {
      // The EP hands large initializers over as a pointer into ORT-owned
      // memory (see lowerOnnxConstants); the compile runs in-process, so it
      // can be read here. Anything else (a constants file) is left alone.
      auto offset = def->getAttrOfType<IntegerAttr>("offset");
      auto size = def->getAttrOfType<IntegerAttr>("size");
      if (loc.getValue() != "*/_ORT_MEM_ADDR_/*" || !offset || !size ||
          size.getInt() != numel * 4)
        return std::nullopt;
      ok = fold(reinterpret_cast<const float *>(
                    static_cast<uintptr_t>(offset.getInt())),
                numel);
    }
    if (!ok)
      return std::nullopt;
    return DenseElementsAttr::getFromRawBuffer(
        withElement(type, f16),
        llvm::ArrayRef<char>(reinterpret_cast<const char *>(half.data()),
                             half.size() * sizeof(uint16_t)));
  }

  Value makeCast(OpBuilder &b, Location loc, Value src, Type elt) {
    OperationState state(loc, "onnx.Cast");
    state.addOperands(src);
    state.addTypes(withElement(src.getType(), elt));
    state.addAttribute("to", TypeAttr::get(elt));
    return b.create(state)->getResult(0);
  }

  // The f16 form of \p v for use by \p user: itself when already f16, the
  // folded constant, or one cast shared by every user.
  Value getHalf(Value v, Operation *user) {
    if (isTensorOf(v.getType(), f16))
      return v;
    auto it = halfOf.find(v);
    if (it != halfOf.end())
      return it->second;
    OpBuilder b(user);
    Value result;
    if (auto data = foldConstant(v)) {
      OperationState state(v.getLoc(), "onnx.Constant");
      state.addTypes(data->getType());
      state.addAttribute("value", *data);
      result = b.create(state)->getResult(0);
      replacedConstants.push_back(v.getDefiningOp());
    } else {
      result = makeCast(b, v.getLoc(), v, f16);
    }
    return halfOf[v] = result;
  }

  // The f32 form of the f16 value \p v for use by \p user.
  Value getFloat(Value v, Operation *user) {
    auto it = floatOf.find(v);
    if (it != floatOf.end())
      return it->second;
    OpBuilder b(user);
    return floatOf[v] = makeCast(b, v.getLoc(), v, f32);
  }

  // Leave \p op in f32: cast every f16 value it (or a region inside it) reads
  // from outside back to f32.
  void makeIsland(Operation *op) {
    op->walk([&](Operation *inner) {
      for (OpOperand &use : inner->getOpOperands()) {
        Value v = use.get();
        if (!isTensorOf(v.getType(), f16))
          continue;
        if (op->isAncestor(v.getParentRegion()->getParentOp()))
          continue; // defined inside this op, never converted
        use.set(getFloat(v, op));
      }
    });
  }

  // Whether every reader of \p v is an anchor, or a layout op whose result
  // is wanted in f16 by the same rule.
  bool wantsHalf(Value v) {
    auto it = wanted.find(v);
    if (it != wanted.end())
      return it->second;
    bool result = !v.use_empty();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      llvm::StringRef name = user->getName().getStringRef();
      if (user->getParentOp() != func.getOperation())
        result = false;
      else if (llvm::is_contained(kAnchors, name))
        continue;
      else if (llvm::is_contained(kLayout, name) &&
               use.getOperandNumber() == 0 && user->getNumResults() == 1 &&
               isTensorOf(user->getResult(0).getType(), f32))
        result &= wantsHalf(user->getResult(0));
      else
        result = false;
      if (!result)
        break;
    }
    return wanted[v] = result;
  }

  // Whether \p op, a pointwise op with an f16 operand, may follow it into f16.
  bool canJoin(Operation *op, llvm::StringRef name) {
    if (name == "onnx.Div")
      return foldConstant(op->getOperand(1)).has_value();
    if (name == "onnx.BatchNormalization") {
      if (op->getNumOperands() != 5 || op->getNumResults() != 1)
        return false;
      for (unsigned i = 1; i < 5; ++i)
        if (!foldConstant(op->getOperand(i)))
          return false;
    }
    return true;
  }

  // Convert \p op to f16, or leave it untouched and return false.
  // \p starts: the op may start an f16 region (an anchor, or a layout op that
  // only feeds anchors) instead of needing an f16 operand.
  bool convert(Operation *op, bool anchor, bool starts = false) {
    llvm::StringRef name = op->getName().getStringRef();
    // Unconvertible shapes first: nothing may be created before the op is
    // known to convert.
    if (op->getNumRegions() != 0 || op->getNumResults() == 0)
      return false;
    for (Value result : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type && isa<TensorType>(result.getType()))
        return false; // unranked
      if (type && type.getElementType().isF64())
        return false;
    }
    if (!isTensorOf(op->getResult(0).getType(), f32))
      return false; // all ops in the lists have a float first result
    bool hasHalf = false;
    llvm::SmallVector<unsigned> toHalf;
    for (auto [i, v] : llvm::enumerate(op->getOperands())) {
      Type type = v.getType();
      if (isTensorOf(type, f16)) {
        hasHalf = true;
        continue;
      }
      if (auto tensor = dyn_cast<TensorType>(type)) {
        if (!tensor.hasRank())
          return false; // unranked: cannot be cast safely
        if (tensor.getElementType().isF64())
          return false;
      }
      if (!isTensorOf(type, f32))
        continue;
      // Resize keeps roi and scales in f32 whatever X is.
      if (name == "onnx.Resize" && i != 0)
        continue;
      toHalf.push_back(i);
    }
    if (!anchor && !starts && !hasHalf)
      return false;
    if (!anchor && !canJoin(op, name))
      return false;
    // Weights must fold at compile time; MatMul's B may also be an
    // activation (attention scores).
    const bool weightsMustFold = name != "onnx.MatMul";
    for (unsigned i : toHalf) {
      const bool isConst = isConstant(op->getOperand(i));
      if (isConst && !foldConstant(op->getOperand(i)))
        return false; // overflows f16 or unreadable
      if (anchor && weightsMustFold && i == 1 && !isConst)
        return false;
    }
    if (anchor && toHalf.empty() && !hasHalf)
      return false;

    for (unsigned i : toHalf)
      op->setOperand(i, getHalf(op->getOperand(i), op));
    for (Value result : op->getResults())
      if (isTensorOf(result.getType(), f32))
        result.setType(withElement(result.getType(), f16));
    return true;
  }

  static bool isConstant(Value v) {
    Operation *def = v.getDefiningOp();
    return def && def->getName().getStringRef() == "onnx.Constant";
  }

  void visit(Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (name == "onnx.Constant")
      return;
    if (llvm::is_contained(kShapeReaders, name))
      return;
    if (llvm::is_contained(kAnchors, name) && convert(op, /*anchor=*/true))
      return;
    const bool starts = llvm::is_contained(kLayout, name) &&
                        op->getNumResults() == 1 && wantsHalf(op->getResult(0));
    if (llvm::is_contained(kPointwise, name) &&
        convert(op, /*anchor=*/false, starts))
      return;
    makeIsland(op);
  }
};

struct OnnxFp16ComputePass
    : public impl::OnnxFp16ComputePassBase<OnnxFp16ComputePass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Quantized and already half-precision models are left exactly as they
    // are.
    bool eligible = true;
    module.walk([&](Operation *op) {
      if (isQuantOp(op->getName().getStringRef()))
        eligible = false;
      for (Type type : op->getOperandTypes())
        eligible &= !isHalfType(type);
      for (Type type : op->getResultTypes())
        eligible &= !isHalfType(type);
      if (auto func = dyn_cast<func::FuncOp>(op)) {
        for (Type type : func.getFunctionType().getInputs())
          eligible &= !isHalfType(type);
        for (Type type : func.getFunctionType().getResults())
          eligible &= !isHalfType(type);
      }
    });
    if (!eligible)
      return;
    for (auto func : module.getOps<func::FuncOp>())
      if (!func.isDeclaration())
        FuncConverter(func).run();
  }
};

} // namespace

} // namespace hip
} // namespace mlir
