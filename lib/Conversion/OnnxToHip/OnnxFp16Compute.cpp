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
//     flow, the function return) is an island: an f16 operand is cast back to
//     f32 in front of it, once per value.
// A value is therefore cast down at most once and back up at most once, and
// graph inputs and outputs stay f32.
//
// Example rewrite:
//   Before:
//     %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () ->
//     tensor<4x3x1x1xf32> %c = "onnx.Conv"(%x, %w) {...} :
//     (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32> %r =
//     "onnx.Relu"(%c) : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32> return %r
//     : tensor<1x4x8x8xf32>
//   After:
//     %xh = "onnx.Cast"(%x) {to = f16} : (tensor<1x3x8x8xf32>) ->
//     tensor<1x3x8x8xf16> %wh = "onnx.Constant"() {value = dense<5.000000e-01>
//     : tensor<4x3x1x1xf16>} : () -> tensor<4x3x1x1xf16> %c  = "onnx.Conv"(%xh,
//     %wh) {...} : (tensor<1x3x8x8xf16>, tensor<4x3x1x1xf16>) ->
//     tensor<1x4x8x8xf16> %r  = "onnx.Relu"(%c) : (tensor<1x4x8x8xf16>) ->
//     tensor<1x4x8x8xf16> %y  = "onnx.Cast"(%r) {to = f32} :
//     (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf32> return %y :
//     tensor<1x4x8x8xf32>
//
// A module with QuantizeLinear / DequantizeLinear (QDQ) ops is converted
// conservatively, so that the int8 path is untouched:
//   * every op that reads a DequantizeLinear result (through layout ops), every
//     op that produces a QuantizeLinear input (through layout ops), and the
//     Q / DQ ops themselves are pinned: they stay exactly as they are;
//   * the sweep above runs once as a dry run on the remaining ops. The ops
//     between the pinned ones form float regions (connected through f32 / f16
//     tensors); a region is converted, whole, only when the time its f16 ops
//     are estimated to save is well above what its casts cost, and the
//     regions together save a worthwhile share of the function (see
//     selectRegions). A float tail too small to pay for its casts or its
//     accuracy cost stays f32.
// A module without QDQ ops is converted exactly as before.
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
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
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

// Zero-copy view ops: contiguous metadata reinterpretations of operand 0 that
// lower without moving data (collapse/expand shape, or direct forwarding for
// Identity). They earn no bandwidth saving and alias operand 0 for boundary
// cast tracking in the QDQ cost model. Transpose lowers to hip.transpose and
// is intentionally excluded.
constexpr llvm::StringLiteral kZeroCopyViews[] = {
    "onnx.Reshape", "onnx.Squeeze", "onnx.Unsqueeze", "onnx.Flatten",
    "onnx.Identity"};

// Ops that only read the shape of their operand: an f16 operand is left as is.
constexpr llvm::StringLiteral kShapeReaders[] = {"onnx.Shape", "onnx.Size"};

// Time model behind the region choice of a module with QDQ ops. The rates are
// measured on the GPU this option targets: f32 and f16 conv throughput, and
// device-to-device copy bandwidth. An anchor takes the larger of its compute
// time and its memory time, in f32 and in f16. A cast next to an anchor fuses
// into the anchor's kernel, so it costs about one launch (3 us) and the tensor
// it crosses is f32 in memory either way (see anchorGain).
constexpr double kBandwidth = 214e9; // bytes/s
constexpr double kF32SecPerFlop = 1.19e-13;
constexpr double kF16SecPerFlop = 4.3e-14;
constexpr double kCastLaunchSec = 3e-6;
// A float region is kept when its f16 ops are estimated to save at least this
// many times what its casts cost (the model is rough, and f16 accuracy is not
// free), and at least kMinNetGainSec in all.
constexpr double kMinGainOverCost = 2.0;
constexpr double kMinNetGainSec = 50e-6;
// f16 costs accuracy, so the regions kept together must also save this share of
// the function's estimated time (every anchor at its f32 time: int8 anchors are
// faster, which makes the share a little strict).
constexpr double kMinTimeShare = 0.02;

// Quantization ops other than plain QuantizeLinear / DequantizeLinear
// (DynamicQuantizeLinear, QLinear*, *Integer, including onnx.Custom ops whose
// function_name matches such as com.microsoft QLinearAdd / QLinearMul) make the
// whole module off limits: the int8 path must not change.
bool isQuantName(llvm::StringRef name) {
  return name.contains("Quant") || name.contains("QLinear") ||
         name.contains("Integer");
}

bool isQuantOp(Operation *op) {
  llvm::StringRef name = op->getName().getStringRef();
  if (isQuantName(name))
    return true;
  if (name == "onnx.Custom") {
    auto fn = op->getAttrOfType<StringAttr>("function_name");
    return fn && isQuantName(fn.getValue());
  }
  return false;
}

// The importer spells com.microsoft QuantizeLinear / DequantizeLinear as
// onnx.Custom (see QdqConversion.cpp); both spellings are QDQ ops.
bool isQdqNamed(Operation *op, llvm::StringRef nativeName,
                llvm::StringRef functionName) {
  llvm::StringRef name = op->getName().getStringRef();
  if (name == nativeName)
    return true;
  auto fn = op->getAttrOfType<StringAttr>("function_name");
  return name == "onnx.Custom" && fn && fn.getValue() == functionName;
}
bool isQ(Operation *op) {
  return isQdqNamed(op, "onnx.QuantizeLinear", "QuantizeLinear");
}
bool isDQ(Operation *op) {
  return isQdqNamed(op, "onnx.DequantizeLinear", "DequantizeLinear");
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
  struct Stats {
    unsigned anchors = 0, regionsKept = 0, regionsSkipped = 0;
  };

  // \p qdq: the module has QDQ ops, see the file comment.
  // \p allowMemorySources: compiler authorized reading process-local ORT
  // memory-address constant carriers while their backing storage is live.
  FuncConverter(func::FuncOp func, bool qdq, bool allowMemorySources)
      : func(func), ctx(func.getContext()), f16(Float16Type::get(ctx)),
        f32(Float32Type::get(ctx)), qdq(qdq),
        allowMemorySources(allowMemorySources) {}

  Stats run() {
    if (!func.getBody().hasOneBlock())
      return stats;
    llvm::SmallVector<Operation *> ops;
    for (Operation &op : func.getBody().front())
      ops.push_back(&op);
    pinMetadataSlices(ops);
    if (qdq) {
      pinQdqNeighbours(ops);
      dry = true;
      for (Operation *op : ops)
        visit(op);
      selectRegions(ops);
      dry = false;
      dryHalf.clear();
      wanted.clear();
    }
    for (Operation *op : ops)
      visit(op);
    for (Operation *constOp : replacedConstants)
      if (constOp->use_empty())
        constOp->erase();
    return stats;
  }

private:
  func::FuncOp func;
  MLIRContext *ctx;
  Type f16, f32;
  bool qdq;
  bool allowMemorySources;
  Stats stats;
  // f16 form of an f32 value: a cast, or the folded constant.
  llvm::DenseMap<Value, Value> halfOf;
  // f32 form of an f16 value.
  llvm::DenseMap<Value, Value> floatOf;
  // Folded constant data, or nullopt when it cannot be folded.
  llvm::DenseMap<Value, std::optional<DenseElementsAttr>> constData;
  llvm::SmallVector<Operation *> replacedConstants;
  // wantsHalf memo.
  llvm::DenseMap<Value, bool> wanted;

  // Ops pinned to f32: metadata slices (all graphs) and Q/DQ neighbours (QDQ).
  llvm::DenseSet<Operation *> pinned;
  llvm::DenseMap<Value, bool> feedsQ;
  // The dry run decides what converts without touching the IR: results that
  // would be f16, the converted ops, and the casts that would be emitted.
  bool dry = false;
  llvm::DenseSet<Value> dryHalf;
  llvm::SmallVector<Operation *> converted;
  llvm::SmallVector<Value> downCasts, upCasts;
  llvm::DenseSet<Value> downSeen, upSeen;
  // After the dry run: only these ops may convert.
  bool restricted = false;
  llvm::DenseSet<Operation *> allowed;

  static bool isTensorOf(Type type, Type elt) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.getElementType() == elt;
  }

  bool isHalf(Value v) {
    return isTensorOf(v.getType(), f16) || dryHalf.count(v);
  }

  bool isPinned(Operation *op) {
    return pinned.count(op) || (restricted && !allowed.count(op));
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
      // memory (see lowerOnnxConstants); only read it when the compiler
      // explicitly authorizes live backing storage, matching
      // ExternalizeConstants. Anything else (a constants file, an unauthorized
      // invocation, or a null address) is left alone.
      if (!allowMemorySources)
        return std::nullopt;
      auto offset = def->getAttrOfType<IntegerAttr>("offset");
      auto size = def->getAttrOfType<IntegerAttr>("size");
      if (loc.getValue() != "*/_ORT_MEM_ADDR_/*" || !offset || !size ||
          offset.getInt() == 0 || size.getInt() <= 0 ||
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
  // folded constant, or one cast shared by every user. A dry run only notes
  // the cast and returns \p v.
  Value getHalf(Value v, Operation *user) {
    if (isHalf(v))
      return v;
    if (dry) {
      if (!foldConstant(v) && downSeen.insert(v).second)
        downCasts.push_back(v);
      return v;
    }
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

  // The f32 form of the f16 value \p v for use by \p user (\p v itself in a
  // dry run, which only notes the cast).
  Value getFloat(Value v, Operation *user) {
    if (dry) {
      if (upSeen.insert(v).second)
        upCasts.push_back(v);
      return v;
    }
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
        if (!isHalf(v))
          continue;
        if (op->isAncestor(v.getParentRegion()->getParentOp()))
          continue; // defined inside this op, never converted
        use.set(getFloat(v, op));
      }
    });
  }

  // Whether every reader of \p v is an eligible anchor, or a layout op whose
  // result is wanted in f16 by the same rule.
  bool wantsHalf(Value v) {
    auto it = wanted.find(v);
    if (it != wanted.end())
      return it->second;
    bool result = !v.use_empty();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      llvm::StringRef name = user->getName().getStringRef();
      if (user->getParentOp() != func.getOperation() || isPinned(user))
        result = false;
      else if (llvm::is_contained(kAnchors, name))
        result &= canConvert(user, /*anchor=*/true);
      else if (llvm::is_contained(kLayout, name) &&
               use.getOperandNumber() == 0 && user->getNumResults() == 1 &&
               isTensorOf(user->getResult(0).getType(), f32) &&
               canConvert(user, /*anchor=*/false, /*starts=*/true))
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
      return op->getNumOperands() >= 2 &&
             foldConstant(op->getOperand(1)).has_value();
    if (name == "onnx.BatchNormalization") {
      if (op->getNumOperands() != 5 || op->getNumResults() != 1)
        return false;
      for (unsigned i = 1; i < 5; ++i)
        if (!foldConstant(op->getOperand(i)))
          return false;
    }
    return true;
  }

  // Check whether \p op can be converted to f16 without mutating the IR.
  // When eligible and \p toHalfOut is non-null, writes the f32 operand indices
  // that must be cast or constant-folded.
  bool canConvert(Operation *op, bool anchor, bool starts = false,
                  llvm::SmallVectorImpl<unsigned> *toHalfOut = nullptr) {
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
      // Resize keeps roi, scales and sizes untouched whatever X is; an
      // already-half metadata operand must neither trigger hasHalf nor pass
      // through unconverted.
      if (name == "onnx.Resize" && i != 0) {
        if (isHalf(v))
          return false;
        continue;
      }
      if (isHalf(v)) {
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
    if (toHalfOut)
      *toHalfOut = std::move(toHalf);
    return true;
  }

  // Convert \p op to f16, or leave it untouched and return false.
  // \p starts: the op may start an f16 region (an anchor, or a layout op that
  // only feeds anchors) instead of needing an f16 operand.
  bool convert(Operation *op, bool anchor, bool starts = false) {
    llvm::SmallVector<unsigned> toHalf;
    if (!canConvert(op, anchor, starts, &toHalf))
      return false;

    for (unsigned i : toHalf) {
      Value half = getHalf(op->getOperand(i), op);
      if (!dry)
        op->setOperand(i, half);
    }
    for (Value result : op->getResults())
      if (isTensorOf(result.getType(), f32)) {
        if (dry)
          dryHalf.insert(result);
        else
          result.setType(withElement(result.getType(), f16));
      }
    if (dry)
      converted.push_back(op);
    else if (anchor)
      ++stats.anchors;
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
    if (isPinned(op)) {
      makeIsland(op);
      return;
    }
    if (llvm::is_contained(kAnchors, name) && convert(op, /*anchor=*/true))
      return;
    const bool starts = llvm::is_contained(kLayout, name) &&
                        op->getNumResults() == 1 && wantsHalf(op->getResult(0));
    if (llvm::is_contained(kPointwise, name) &&
        convert(op, /*anchor=*/false, starts))
      return;
    makeIsland(op);
  }

  // Ops whose result does not depend on the float values of their operands:
  // backward metadata pinning stops before them so shape-derived scales
  // (e.g. Shape(conv) -> Cast -> Div -> Resize) do not pin the data path.
  static bool isDataIndependent(Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    return name == "onnx.Constant" || llvm::is_contained(kShapeReaders, name) ||
           name == "onnx.RandomNormalLike" ||
           name == "onnx.RandomUniformLike" || name == "onnx.EyeLike";
  }

  static bool isZeroCopyView(Operation *op) {
    return op &&
           llvm::is_contained(kZeroCopyViews, op->getName().getStringRef());
  }

  // Pin the backward slice of float metadata operands whose f16 rounding would
  // change output dimensions or sampling (Resize roi/scales/sizes, Upsample
  // scales, float Range start/limit/delta). Runs on all graphs before
  // conversion, stopping at shape-only / data-independent ops.
  void pinMetadataSlices(llvm::ArrayRef<Operation *> ops) {
    llvm::SmallVector<Operation *> worklist;
    auto enqueue = [&](Value v) {
      Operation *def = v.getDefiningOp();
      if (!def || def->getParentOp() != func.getOperation() ||
          isDataIndependent(def))
        return;
      if (pinned.insert(def).second)
        worklist.push_back(def);
    };
    for (Operation *op : ops) {
      llvm::StringRef name = op->getName().getStringRef();
      if (name == "onnx.Resize" || name == "onnx.Upsample") {
        for (unsigned i = 1; i < op->getNumOperands(); ++i)
          enqueue(op->getOperand(i));
      } else if (name == "onnx.Range" && op->getNumResults() > 0 &&
                 isTensorOf(op->getResult(0).getType(), f32)) {
        for (Value v : op->getOperands())
          enqueue(v);
      }
    }
    while (!worklist.empty()) {
      Operation *cur = worklist.pop_back_val();
      llvm::StringRef name = cur->getName().getStringRef();
      // CastLike's operand 1 is only a type donor, not data.
      const unsigned limit = name == "onnx.CastLike"
                                 ? std::min(1u, cur->getNumOperands())
                                 : cur->getNumOperands();
      for (unsigned i = 0; i < limit; ++i)
        enqueue(cur->getOperand(i));
    }
  }

  //===--------------------------------------------------------------------===//
  // QDQ modules
  //===--------------------------------------------------------------------===//

  // Whether \p v is a DequantizeLinear result, possibly behind layout ops.
  static bool fromDq(Value v) {
    while (Operation *def = v.getDefiningOp()) {
      if (isDQ(def))
        return true;
      if (!llvm::is_contained(kLayout, def->getName().getStringRef()) ||
          def->getNumOperands() == 0)
        return false;
      v = def->getOperand(0);
    }
    return false;
  }

  // Whether \p v is a QuantizeLinear input, possibly behind layout ops.
  bool toQ(Value v) {
    auto it = feedsQ.find(v);
    if (it != feedsQ.end())
      return it->second;
    bool result = false;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (use.getOperandNumber() == 0 &&
          (isQ(user) ||
           (llvm::is_contained(kLayout, user->getName().getStringRef()) &&
            user->getNumResults() == 1 && toQ(user->getResult(0))))) {
        result = true;
        break;
      }
    }
    return feedsQ[v] = result;
  }

  // The int8 path stays as it is: the Q and DQ ops, every op that reads a DQ
  // result and every op that writes a Q input (layout ops in between included)
  // are never converted. That keeps the operands the int8 planner matches.
  void pinQdqNeighbours(llvm::ArrayRef<Operation *> ops) {
    for (Operation *op : ops) {
      bool pin = isQ(op) || isDQ(op);
      for (Value v : op->getOperands())
        pin |= fromDq(v);
      for (Value v : op->getResults())
        pin |= toQ(v);
      if (pin)
        pinned.insert(op);
    }
  }

  static int64_t numElems(Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor)
      return 1;
    int64_t n = 1;
    for (int64_t d : tensor.getShape())
      n *= d == ShapedType::kDynamic ? 1 : d;
    return n;
  }

  static int64_t dim(Type type, int64_t i) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || tensor.getRank() == 0)
      return 1;
    if (i < 0)
      i += tensor.getRank();
    if (i < 0 || i >= tensor.getRank())
      return 1;
    int64_t d = tensor.getShape()[i];
    return d == ShapedType::kDynamic ? 1 : d;
  }

  // Multiply-adds of an anchor, times 2.
  static double anchorFlops(Operation *op) {
    if (op->getNumOperands() < 2 || op->getNumResults() == 0)
      return 0.0;
    llvm::StringRef name = op->getName().getStringRef();
    Type x = op->getOperand(0).getType(), w = op->getOperand(1).getType();
    double out = numElems(op->getResult(0).getType());
    if (name == "onnx.Conv") {
      int64_t oc = dim(w, 0);
      return oc == 0 ? 0.0 : 2 * out * (numElems(w) / oc);
    }
    if (name == "onnx.ConvTranspose") {
      int64_t ic = dim(w, 0);
      return ic == 0 ? 0.0 : 2 * numElems(x) * (numElems(w) / ic);
    }
    if (name == "onnx.Gemm") {
      auto transA = op->getAttrOfType<IntegerAttr>("transA");
      int64_t k =
          (transA && !transA.getValue().isZero()) ? dim(x, 0) : dim(x, 1);
      return 2 * out * k;
    }
    return 2 * out * dim(x, -1); // MatMul
  }

  // Estimated seconds an anchor saves by running in f16: the larger of
  // compute and memory time, in f32 minus in f16. A tensor that crosses the
  // region boundary through a cast (possibly behind converted zero-copy views)
  // is read or written in f32 either way (the cast fuses into the anchor or
  // costs its own pass), so it earns no memory saving; weights and tensors
  // inside the region do.
  template <typename AliasRootFn>
  double anchorGain(Operation *op, const AliasRootFn &aliasRoot,
                    const llvm::DenseSet<Value> &downRoots,
                    const llvm::DenseSet<Value> &upRoots) {
    double bytes32 = 0, bytes16 = 0;
    auto count = [&](Value v, bool boundary) {
      if (!isa<RankedTensorType>(v.getType()))
        return;
      const double n = numElems(v.getType());
      bytes32 += n * 4;
      bytes16 += n * (boundary ? 4 : 2);
    };
    for (Value v : op->getOperands())
      count(v, downRoots.count(aliasRoot(v)));
    for (Value v : op->getResults())
      count(v, upRoots.count(aliasRoot(v)));
    const double flops = anchorFlops(op);
    return std::max(flops * kF32SecPerFlop, bytes32 / kBandwidth) -
           std::max(flops * kF16SecPerFlop, bytes16 / kBandwidth);
  }

  // A converted pointwise or layout op moves half the bytes of its f32 form,
  // except at the region boundary (see anchorGain). Zero-copy view ops do not
  // move data, so they contribute no bandwidth saving.
  template <typename AliasRootFn>
  double pointwiseGain(Operation *op, const AliasRootFn &aliasRoot,
                       const llvm::DenseSet<Value> &downRoots,
                       const llvm::DenseSet<Value> &upRoots) {
    if (isZeroCopyView(op))
      return 0.0;
    double bytes = 0;
    for (Value v : op->getOperands()) {
      Value root = aliasRoot(v);
      if (isa<RankedTensorType>(v.getType()) && !downRoots.count(root) &&
          !isConstant(root))
        bytes += numElems(v.getType()) * 2;
    }
    for (Value v : op->getResults())
      if (isa<RankedTensorType>(v.getType()) && !upRoots.count(aliasRoot(v)))
        bytes += numElems(v.getType()) * 2;
    return bytes / kBandwidth;
  }

  static double castCost(Value) { return kCastLaunchSec; }

  // Group the ops between the pinned int8 neighbourhoods into float regions
  // (connected through f32 / f16 tensors, whatever the op), and keep the
  // converted ops of each region whose anchors save kMinGainOverCost times the
  // cost of the casts it needs. A region is kept or dropped whole: an islands
  // chain such as MatMul, Softmax, MatMul is not left half converted, which
  // would split what rocMLIR fuses.
  void selectRegions(llvm::ArrayRef<Operation *> ops) {
    llvm::DenseMap<Operation *, Operation *> parent;
    for (Operation *op : ops)
      if (op->getNumResults() != 0 && !pinned.count(op) &&
          !isConstant(op->getResult(0)))
        parent[op] = op;
    auto find = [&](Operation *op) {
      while (parent[op] != op)
        op = parent[op] = parent[parent[op]];
      return op;
    };
    for (auto &entry : parent)
      for (Value v : entry.first->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && parent.count(def) && isTensorOf(v.getType(), f32))
          parent[find(entry.first)] = find(def);
      }
    llvm::DenseSet<Operation *> convertedSet(converted.begin(),
                                             converted.end());
    auto aliasRoot = [&](Value v) {
      while (Operation *def = v.getDefiningOp()) {
        if (!isZeroCopyView(def) || !convertedSet.count(def) ||
            def->getNumOperands() == 0)
          break;
        v = def->getOperand(0);
      }
      return v;
    };
    llvm::DenseSet<Value> downRoots, upRoots;
    for (Value v : downCasts)
      downRoots.insert(aliasRoot(v));
    for (Value v : upCasts)
      upRoots.insert(aliasRoot(v));
    struct Region {
      double gain = 0, cost = 0;
      llvm::SmallVector<Operation *> ops;
    };
    llvm::DenseMap<Operation *, Region> regions;
    for (Operation *op : converted) {
      Region &r = regions[find(op)];
      r.ops.push_back(op);
      if (llvm::is_contained(kAnchors, op->getName().getStringRef()))
        r.gain += anchorGain(op, aliasRoot, downRoots, upRoots);
      else
        r.gain += pointwiseGain(op, aliasRoot, downRoots, upRoots);
    }
    llvm::DenseSet<std::pair<Operation *, Value>> downCounted;
    for (Value v : downCasts) {
      Value root = aliasRoot(v);
      for (Operation *user : v.getUsers())
        if (convertedSet.count(user)) {
          Operation *region = find(user);
          if (downCounted.insert({region, root}).second)
            regions[region].cost += castCost(v);
        }
    }
    llvm::DenseSet<std::pair<Operation *, Value>> upCounted;
    for (Value v : upCasts)
      if (Operation *def = v.getDefiningOp(); def && convertedSet.count(def)) {
        Operation *region = find(def);
        if (upCounted.insert({region, aliasRoot(v)}).second)
          regions[region].cost += castCost(v);
      }
    double keptGain = 0, total = 0;
    for (Operation *op : ops)
      if (llvm::is_contained(kAnchors, op->getName().getStringRef()))
        total += anchorFlops(op) * kF32SecPerFlop;
    for (auto &entry : regions) {
      Region &r = entry.second;
      if (r.gain >= kMinGainOverCost * r.cost &&
          r.gain - r.cost >= kMinNetGainSec) {
        allowed.insert(r.ops.begin(), r.ops.end());
        keptGain += r.gain;
        ++stats.regionsKept;
      } else {
        ++stats.regionsSkipped;
      }
    }
    if (keptGain < kMinTimeShare * total) {
      stats.regionsSkipped += stats.regionsKept;
      stats.regionsKept = 0;
      allowed.clear();
    }
    restricted = true;
  }
};

struct OnnxFp16ComputePass
    : public impl::OnnxFp16ComputePassBase<OnnxFp16ComputePass> {
  OnnxFp16ComputePass() = default;
  explicit OnnxFp16ComputePass(bool allowMemorySources)
      : allowMemorySources(allowMemorySources) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Models with a quantization op other than plain QuantizeLinear /
    // DequantizeLinear, and already half-precision models, are left exactly
    // as they are.
    bool eligible = true, qdq = false;
    module.walk([&](Operation *op) {
      if (isQ(op) || isDQ(op))
        qdq = true;
      else if (isQuantOp(op))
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
      if (!func.isDeclaration()) {
        FuncConverter::Stats stats =
            FuncConverter(func, qdq, allowMemorySources).run();
        anchorsConverted += stats.anchors;
        regionsKept += stats.regionsKept;
        regionsSkipped += stats.regionsSkipped;
      }
  }

  bool allowMemorySources = false;
};

} // namespace

std::unique_ptr<mlir::Pass> createOnnxFp16ComputePass(bool allowMemorySources) {
  return std::make_unique<OnnxFp16ComputePass>(allowMemorySources);
}

} // namespace hip
} // namespace mlir
