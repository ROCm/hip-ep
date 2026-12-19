/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Merges hip.matmul / hip.gemm / hip.matmul_nbits / hip.conv ops that apply
// constant weights to the same activation into one wider op, and slices the
// result back apart.
//
// Projections that read one tensor (the Q, K and V projections of attention,
// or the parallel 1x1 convolutions of an Inception module, for example) run as
// separate small kernels. Each is too small to fill the GPU, so the launches
// are latency-bound. Concatenating the weights (and, for hip.gemm and
// hip.conv, the biases) along N, the output channels, gives one kernel with
// the same total work:
//
//   %q = hip.matmul ins(%x, %wq)      : [M, K] x [K, Nq] -> [M, Nq]
//   %k = hip.matmul ins(%x, %wk)      : [M, K] x [K, Nk] -> [M, Nk]
//
//   %w  = hip.constant  (wq | wk along N)                : [K, Nq + Nk]
//   %qk = hip.matmul ins(%x, %w)                         : [M, Nq + Nk]
//   %q  = tensor.extract_slice %qk[.., 0]  [.., Nq]
//   %k  = tensor.extract_slice %qk[.., Nq] [.., Nk]
//
// A hip.matmul_nbits stores its packed weights as [N, k_blocks, blob] bytes and
// its scales with N outermost, so the concatenation along N is a plain append
// of each sibling's bytes and the merged op just has a larger N attribute. A
// transposed matmul or gemm weight [N, K] and a convolution filter [N, C, ...]
// also have N outermost, so they merge the same way. A convolution is sliced
// along its channel dimension; the others along their last.
//
// The pointwise ops that follow every member of a group in the same way (a
// Relu after each convolution, say) are applied once to the merged result,
// before the slices, where the kernel of the wide op takes them as its
// epilogue. Only the leading ops that all members share move; a member's other
// ops stay on its slice. An epilogue op must map one tensor operand element by
// element, take only inline scalar constants besides it, keep the type, and be
// the only reader of the op before it.
//
// A member's own multiply, divide or negate by a scalar constant (the scale on
// the Q projection in front of an attention, say), also behind reshapes and
// transposes of its result, is folded into that member's rows of the merged
// weights and bias instead. On its slice it could not be the
// epilogue of the wide op, and the reader would recompute it on every reload.
// See mergeGroup.
//
// The slices are strided views of the merged result, so a reader that needs
// contiguous memory gets a copy from PromoteStridedHipOperands. The pass runs
// at the start of the rocMLIR fusion and, by default, merges only siblings in
// the entry block of main_graph whose one reader is an anchor, through fusable
// views and pointwise ops: the anchor fusion then reads the slice in place.
//
// The merged weights are new inline hip.constants built from the siblings'
// payloads, so every weight must be readable at compile time (inline or
// file-backed carriers; memory-address carriers are not read). The original
// weights are left for their other users.
//
// Ops are siblings when they are in one block, are the same kind, read the
// same context and activation, and have constant weights with the same K and
// element type, the same transB, no transposed A, and static K and N (batch
// and M dims may be dynamic). A hip.gemm needs alpha = beta = 1 and a
// constant bias of shape [N], on every member or on none. A hip.matmul_nbits
// must have no zero points, g_idx or bias, and equal attributes other than N.
// A hip.conv must be ungrouped, with equal kernel shape, strides, pads and
// dilations and a constant bias [N] on every member or none. Two activations
// count as the same when one is the other or when they are results of
// equivalent side-effect-free ops over the same operands (for example,
// repeated reshapes of one tensor). A group needs at least min-siblings
// members.

#include "ConvFusion.h"
#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_MERGESIBLINGMATMULSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

enum class Kind { Matmul, Gemm, NBits, Conv };

/// One matmul, gemm, matmul_nbits or conv that can join a merge group.
struct Sibling {
  Operation *op;
  Kind kind;
  Value ctx;
  Value activation;
  Value init;
  // [K, N] for matmul/gemm ([N, K] with transB); packed [N, ...] for nbits;
  // [N, C, ...] for conv.
  ConstantOp weights;
  ConstantOp bias;   // gemm or conv bias, else null
  ConstantOp scales; // nbits scales, else null
  int64_t k;         // the reduction extent (the channel count for conv)
  int64_t n;         // the extent that merging grows: N, or conv's channels
  Type elementType;
  bool transB = false;
  // The attributes that must match across a group: nbits' without N, conv's
  // kernel shape, strides, pads, dilations and group. Null for matmul/gemm.
  DictionaryAttr sharedAttrs;
  // A conv admitted by its shared readers (hasSharedReaders) and not by
  // readByKernel, and the number of pointwise ops up to the value those
  // readers read, all of which must move onto the merged result.
  bool sharedReaders = false;
  size_t readerChain = 0;
};

struct Group {
  OperationName kind;
  Value ctx;
  Value activation;
  bool hasBias;
  SmallVector<Sibling> members;
  // The merged op gets the derived mark of the conv rewrites (ConvFusion.h).
  bool markDerived = false;
};

bool isByteSizedFloat(Type type) {
  return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
}

/// True when `a` and `b` are the same value, or results of equivalent
/// side-effect-free ops over the same operands.
bool sameActivation(Value a, Value b) {
  if (a == b)
    return true;
  auto ra = dyn_cast<OpResult>(a);
  auto rb = dyn_cast<OpResult>(b);
  if (!ra || !rb || ra.getResultNumber() != rb.getResultNumber())
    return false;
  Operation *opA = ra.getOwner();
  Operation *opB = rb.getOwner();
  return isMemoryEffectFree(opA) && isMemoryEffectFree(opB) &&
         OperationEquivalence::isEquivalentTo(
             opA, opB, OperationEquivalence::IgnoreLocations);
}

/// The shape checks shared by every kind: `a` is [..., K], the result is
/// [..., N], the batch and M dims agree, and K and N are static.
bool checkActivationAndResult(RankedTensorType aType,
                              RankedTensorType resultType, int64_t k,
                              int64_t n) {
  if (aType.getRank() < 2 || resultType.getRank() != aType.getRank())
    return false;
  if (aType.getShape().back() != k || resultType.getShape().back() != n)
    return false;
  for (int64_t dim : llvm::seq<int64_t>(aType.getRank() - 1))
    if (resultType.getDimSize(dim) != aType.getDimSize(dim))
      return false;
  return true;
}

/// `op` as a sibling candidate, or nullopt when it does not qualify.
std::optional<Sibling> asSibling(Operation *op) {
  if (op->getNumResults() != 1)
    return std::nullopt;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return std::nullopt;

  Sibling s{};
  s.op = op;
  Value a, b, c;
  if (auto matmul = dyn_cast<MatmulOp>(op)) {
    if (matmul.getTransA() != 0)
      return std::nullopt;
    s.transB = matmul.getTransB() != 0;
    s.kind = Kind::Matmul;
    s.ctx = matmul.getCtx();
    a = matmul.getA();
    b = matmul.getB();
    s.init = matmul.getOutput();
  } else if (auto gemm = dyn_cast<GemmOp>(op)) {
    if (gemm.getTransA() != 0)
      return std::nullopt;
    s.transB = gemm.getTransB() != 0;
    s.kind = Kind::Gemm;
    s.ctx = gemm.getCtx();
    a = gemm.getInputA();
    b = gemm.getInputB();
    c = gemm.getInputC();
    s.init = gemm.getOutput();
    // The merged bias carries no per-member scale.
    if (c && (gemm.getAlpha().convertToFloat() != 1.0f ||
              gemm.getBeta().convertToFloat() != 1.0f))
      return std::nullopt;
    if (!c && gemm.getAlpha().convertToFloat() != 1.0f)
      return std::nullopt;
  } else if (auto nbits = dyn_cast<MatMulNBitsOp>(op)) {
    // Zero points, g_idx and bias have layouts this pass does not merge.
    if (nbits.getZeroPoints() || nbits.getGIdx() || nbits.getBias())
      return std::nullopt;
    s.kind = Kind::NBits;
    s.ctx = nbits.getHandle();
    a = nbits.getA();
    b = nbits.getB();
    s.init = nbits.getOutput();
    s.scales = nbits.getScales().getDefiningOp<ConstantOp>();
    if (!s.scales)
      return std::nullopt;
    s.k = nbits.getK();
    s.n = nbits.getN();
    NamedAttrList attrs(op->getAttrs());
    attrs.erase("N");
    s.sharedAttrs = attrs.getDictionary(op->getContext());
  } else if (auto conv = dyn_cast<ConvOp>(op)) {
    // A conv that the add merge or the concat split wrote has its form.
    if (conv.getGroup() != 1 || convfusion::isDerived(op))
      return std::nullopt;
    s.kind = Kind::Conv;
    s.ctx = conv.getCtx();
    a = conv.getInput();
    b = conv.getWeights();
    c = conv.getBias();
    s.init = conv.getOutput();
    NamedAttrList attrs;
    for (StringRef name :
         {"kernel_shape", "strides", "pads", "dilations", "group"})
      attrs.set(name, op->getAttr(name));
    s.sharedAttrs = attrs.getDictionary(op->getContext());
  } else {
    return std::nullopt;
  }
  s.activation = a;

  auto aType = dyn_cast<RankedTensorType>(a.getType());
  auto bType = dyn_cast<RankedTensorType>(b.getType());
  if (!aType || !bType || !bType.hasStaticShape())
    return std::nullopt;
  Type elementType = aType.getElementType();
  if (!isByteSizedFloat(elementType) ||
      resultType.getElementType() != elementType)
    return std::nullopt;
  s.elementType = elementType;

  s.weights = b.getDefiningOp<ConstantOp>();
  if (!s.weights || !s.init.getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;

  if (s.kind == Kind::NBits) {
    if (!checkActivationAndResult(aType, resultType, s.k, s.n))
      return std::nullopt;
    // Packed weights and scales put N outermost, so rows concatenate as bytes.
    auto scalesType = dyn_cast<RankedTensorType>(s.scales.getType());
    if (bType.getRank() < 2 || bType.getDimSize(0) != s.n || !scalesType ||
        !scalesType.hasStaticShape() ||
        scalesType.getNumElements() % s.n != 0 ||
        (scalesType.getRank() > 1 && scalesType.getDimSize(0) != s.n))
      return std::nullopt;
    return s;
  }

  if (bType.getElementType() != elementType)
    return std::nullopt;
  if (s.kind == Kind::Conv) {
    // Filter [N, C, spatial...] on an activation [batch, C, spatial...]: the
    // result shares the batch and spatial dims and has N channels.
    if (bType.getRank() != aType.getRank() || aType.getRank() < 3 ||
        resultType.getRank() != aType.getRank())
      return std::nullopt;
    s.n = bType.getDimSize(0);
    s.k = bType.getDimSize(1);
    if (aType.getDimSize(1) != s.k || resultType.getDimSize(1) != s.n ||
        aType.getDimSize(0) != resultType.getDimSize(0))
      return std::nullopt;
  } else {
    if (bType.getRank() != 2)
      return std::nullopt;
    s.k = bType.getDimSize(s.transB ? 1 : 0);
    s.n = bType.getDimSize(s.transB ? 0 : 1);
    if (!checkActivationAndResult(aType, resultType, s.k, s.n))
      return std::nullopt;
  }

  if (c) {
    auto cType = dyn_cast<RankedTensorType>(c.getType());
    if (!cType || cType.getRank() != 1 || cType.getDimSize(0) != s.n ||
        cType.getElementType() != elementType)
      return std::nullopt;
    s.bias = c.getDefiningOp<ConstantOp>();
    if (!s.bias)
      return std::nullopt;
  }
  return s;
}

/// The payload bytes of `data`, expanded when it is a splat.
SmallVector<char> payloadBytes(DenseElementsAttr data, size_t elementBytes) {
  ArrayRef<char> raw = data.getRawData();
  if (!data.isSplat())
    return SmallVector<char>(raw.begin(), raw.end());
  SmallVector<char> bytes;
  bytes.reserve(data.getNumElements() * elementBytes);
  for (int64_t i = 0, e = data.getNumElements(); i < e; ++i)
    bytes.append(raw.begin(), raw.begin() + elementBytes);
  return bytes;
}

size_t elementByteWidth(Type type) {
  return (type.getIntOrFloatBitWidth() + 7) / 8;
}

/// The payload bytes of `constant`, expanded when it is a splat. Returns
/// failure when the constant cannot be read.
FailureOr<SmallVector<char>> readPayload(ConstantOp constant,
                                         size_t elementBytes) {
  auto type = cast<RankedTensorType>(constant.getType());
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return failure();
  return payloadBytes(*data, elementBytes);
}

/// Concatenates row-major [rows, n_i] payloads along the second dim.
SmallVector<char> concatAlongN(ArrayRef<SmallVector<char>> payloads,
                               ArrayRef<int64_t> widths, int64_t rows,
                               size_t elementBytes) {
  int64_t totalN = 0;
  for (int64_t n : widths)
    totalN += n;
  SmallVector<char> merged(static_cast<size_t>(rows * totalN) * elementBytes);
  size_t out = 0;
  for (int64_t row : llvm::seq<int64_t>(rows)) {
    for (auto [n, bytes] : llvm::zip_equal(widths, payloads)) {
      size_t rowBytes = static_cast<size_t>(n) * elementBytes;
      std::memcpy(merged.data() + out, bytes.data() + row * rowBytes, rowBytes);
      out += rowBytes;
    }
  }
  return merged;
}

/// Appends `payloads` back to back. Valid when N is the outermost dimension of
/// every payload.
SmallVector<char> appendPayloads(ArrayRef<SmallVector<char>> payloads) {
  SmallVector<char> merged;
  for (const SmallVector<char> &bytes : payloads)
    merged.append(bytes.begin(), bytes.end());
  return merged;
}

/// `type` with its N-outermost extent grown to cover `totalN` rows. A rank-1
/// constant holds N rows of equal length flattened.
RankedTensorType growOuter(RankedTensorType type, int64_t n, int64_t totalN) {
  SmallVector<int64_t> shape(type.getShape());
  if (type.getRank() == 1)
    shape[0] = type.getNumElements() / n * totalN;
  else
    shape[0] = totalN;
  return RankedTensorType::get(shape, type.getElementType());
}

Value createConstant(IRRewriter &rewriter, Location loc, RankedTensorType type,
                     ArrayRef<char> bytes) {
  return ConstantOp::create(rewriter, loc, type,
                            DenseElementsAttr::getFromRawBuffer(type, bytes))
      .getResult();
}

/// The tensor operand of a pointwise op whose other inputs are inline scalar
/// constants: the op then maps each element of that operand on its own.
OpOperand *getDataOperand(Operation *op) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dps || dps.getNumDpsInits() != 1 || op->getNumResults() != 1)
    return nullptr;
  OpOperand *data = nullptr;
  for (OpOperand *input : dps.getDpsInputOperands()) {
    Value value = input->get();
    if (!isa<RankedTensorType>(value.getType()) ||
        isInlineScalarConstant(value))
      continue;
    if (data)
      return nullptr;
    data = input;
  }
  return data;
}

/// The pointwise ops that follow `value` in `block`, each the only reader of
/// the one before, mapping its data operand element by element and keeping the
/// type. This is what the kernel of the sibling would take as its epilogue.
/// Ops in a nested region are not taken: hoisting them would move a use of a
/// region argument out of its scope, and run them unconditionally. Nor is an
/// op that does not lower inside a kernel (a floating-point mod, say): moved
/// onto the merged result it would still run as a HIP op, and the slices that
/// feed the readers would then be copied.
SmallVector<Operation *> getEpilogue(Value value, Block *block) {
  SmallVector<Operation *> ops;
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    if (user->getBlock() != block || !isFusablePointwise(user) ||
        !isTosaLowerableInKernel(user))
      break;
    OpOperand *data = getDataOperand(user);
    if (!data || data->get() != value ||
        user->getResult(0).getType() != value.getType())
      break;
    ops.push_back(user);
    value = user->getResult(0);
  }
  return ops;
}

/// Whether two epilogue ops compute the same function of their data operand:
/// the same op and attributes, and equal scalar constants in the same places.
bool isSameEpilogueOp(Operation *a, Operation *b) {
  if (a->getName() != b->getName() ||
      a->getAttrDictionary() != b->getAttrDictionary() ||
      a->getNumOperands() != b->getNumOperands())
    return false;
  OpOperand *dataA = getDataOperand(a);
  OpOperand *dataB = getDataOperand(b);
  if (dataA->getOperandNumber() != dataB->getOperandNumber())
    return false;
  auto dps = cast<DestinationStyleOpInterface>(a);
  // Every operand other than the data and the DPS inits is either a constant,
  // compared by value, or a value the epilogue keeps as it is (a context, say),
  // which must then be the same value on both members.
  for (OpOperand &operand : a->getOpOperands()) {
    if (&operand == dataA || dps.isDpsInit(&operand))
      continue;
    Value valueA = operand.get();
    Value valueB = b->getOperand(operand.getOperandNumber());
    if (auto constA = valueA.getDefiningOp<ConstantOp>()) {
      auto constB = valueB.getDefiningOp<ConstantOp>();
      if (!constB || constA.getValueAttr() != constB.getValueAttr() ||
          constA.getType() != constB.getType())
        return false;
    } else if (valueA != valueB) {
      return false;
    }
  }
  return true;
}

/// The number of leading epilogue ops that every member applies in the same
/// way. Those run once on the merged result; the rest stay on each slice.
size_t commonEpilogueLength(ArrayRef<SmallVector<Operation *>> epilogues) {
  size_t common = epilogues.front().size();
  for (const SmallVector<Operation *> &other : epilogues.drop_front()) {
    size_t n = 0;
    while (n < common && n < other.size() &&
           isSameEpilogueOp(epilogues.front()[n], other[n]))
      ++n;
    common = n;
  }
  return common;
}

/// How many of the first `count` ops of `epilogue` can be cloned right before
/// `insertion`. A clone keeps every operand but its data, its init and its
/// scalar constants, which are cloned with it (a context, say), and those must
/// be defined before `insertion`: a context made by a call between the
/// siblings, or a loop argument, would be used out of scope. The ops past the
/// first that cannot move depend on it, so they stay too.
size_t hoistablePrefix(ArrayRef<Operation *> epilogue, size_t count,
                       Operation *insertion, DominanceInfo &dominance) {
  for (size_t n : llvm::seq<size_t>(count)) {
    Operation *op = epilogue[n];
    OpOperand *data = getDataOperand(op);
    auto dps = cast<DestinationStyleOpInterface>(op);
    for (OpOperand &operand : op->getOpOperands()) {
      if (&operand == data || dps.isDpsInit(&operand))
        continue;
      Value value = operand.get();
      if (dps.isDpsInput(&operand) && value.getDefiningOp<ConstantOp>())
        continue;
      if (!dominance.properlyDominates(value, insertion))
        return n;
    }
  }
  return count;
}

/// How many of the first `count` ops of `epilogue` the merged op's kernel can
/// take as its epilogue. A float matmul or gemm with few columns and a long
/// reduction relies on split-K, which the anchor fusion keeps only for linear
/// epilogue ops and f32/f16 outputs. Merging widens the columns, so a group
/// whose members each relied on split-K may still rely on it, or may start
/// to: hoisting an op the kernel then cannot take would leave it a kernel of
/// its own, where on the slices it was a prologue of the readers.
size_t splitKEpiloguePrefix(ArrayRef<Operation *> epilogue, size_t count,
                            const Sibling &first, int64_t totalN) {
  if (first.kind != Kind::Matmul && first.kind != Kind::Gemm)
    return count;
  if (!isa<FloatType>(first.elementType) || totalN > kSplitKMaxColumns ||
      first.k < kSplitKMinDepthPerColumn * totalN)
    return count;
  DenseSet<Value> fromKernel{first.op->getResult(0)};
  size_t prefix = 0;
  for (size_t n : llvm::seq<size_t>(count)) {
    Operation *op = epilogue[n];
    if (!isSplitKEpilogueOp(*op, fromKernel))
      break;
    fromKernel.insert(op->getResult(0));
    Type type = getElementTypeOrSelf(op->getResult(0).getType());
    if (type.isF32() || type.isF16())
      prefix = n + 1;
  }
  return prefix;
}

/// One step of a member's own scale: every element multiplied or divided by a
/// constant.
struct ScaleStep {
  double factor;
  bool divide;
};

/// `op` as a scale of `data`: a hip.neg of it, a hip.mul of it by a scalar
/// factor on either side, or a hip.div of it by a scalar factor. A scalar
/// factor (getScalarFactor) is a rank-0 constant of `elementType`, or the
/// hip.reciprocal of one, which is how an imported division by a constant
/// arrives; either way the step keeps the constant and divides by it, so a
/// weight is divided once rather than multiplied by a rounded reciprocal.
///
/// The factor must be finite and non-zero as the graph computes it
/// (getScalarFactorValue): the constant, and the reciprocal that the graph
/// rounds to `elementType`, which must neither overflow nor underflow there.
/// The reciprocal of an f16 constant below 2^-16 is an infinity, and that of
/// one above 2^14 is a subnormal number that lost bits; the graph multiplies
/// by that value, and a division of the weights by the constant would not.
std::optional<ScaleStep> getScaleStep(Operation *op, Value data,
                                      Type elementType) {
  if (op->getNumResults() != 1 || op->getResult(0).getType() != data.getType())
    return std::nullopt;
  if (auto neg = dyn_cast<NegOp>(op))
    return neg.getX() == data ? std::optional(ScaleStep{-1.0, false})
                              : std::nullopt;
  Value scalar;
  bool divide = false;
  if (auto mul = dyn_cast<MulOp>(op)) {
    if ((mul.getLhs() == data) == (mul.getRhs() == data))
      return std::nullopt;
    scalar = mul.getLhs() == data ? mul.getRhs() : mul.getLhs();
  } else if (auto div = dyn_cast<DivOp>(op)) {
    if (div.getLhs() != data || div.getRhs() == data)
      return std::nullopt;
    scalar = div.getRhs();
    divide = true;
  } else {
    return std::nullopt;
  }
  auto type = dyn_cast<RankedTensorType>(scalar.getType());
  if (!type || type.getRank() != 0 || type.getElementType() != elementType)
    return std::nullopt;
  std::optional<ScalarFactor> factor = getScalarFactor(scalar);
  if (!factor || !factor->value.isFiniteNonZero() ||
      &factor->value.getSemantics() !=
          &cast<FloatType>(elementType).getFloatSemantics())
    return std::nullopt;
  bool outOfRange = false;
  std::optional<APFloat> inGraph = getScalarFactorValue(scalar, &outOfRange);
  if (!inGraph || outOfRange || !inGraph->isFiniteNonZero())
    return std::nullopt;
  APFloat value = factor->value;
  bool losesInfo;
  value.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  return ScaleStep{value.convertToDouble(), divide != factor->divide};
}

/// Whether `op` only moves the elements of `value`, its source: a static
/// reshape or a hip.transpose. A scalar scale commutes with it.
bool movesElements(Operation *op, Value value) {
  if (op->getNumResults() != 1)
    return false;
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
    return op->getOperand(0) == value;
  if (auto transpose = dyn_cast<TransposeOp>(op))
    return llvm::is_contained(transpose.getDpsInputs(), value);
  return false;
}

/// A member's op whose scale is folded into the weights, and the value that
/// its readers read instead.
struct FoldedOp {
  Operation *op;
  Value data;
};

/// A member's own scale: the ops to fold with their steps, and the steps of
/// the shared scale ops in front of them, which stay on the merged result.
struct OwnScale {
  SmallVector<FoldedOp> ops;
  SmallVector<ScaleStep> steps;
  SmallVector<ScaleStep> shared;
};

/// The member's own scale ops, which fold into its rows of the merged weights
/// (and bias), and their steps. `shared` are the ops that run on the merged
/// result; `start` is the value after them (the member's result when there
/// are none).
///
/// Position: from `start`, the member's ops are walked along single readers
/// in its block. An op that only moves elements (movesElements) is passed
/// over and stays; a scale op (getScaleStep) is folded; the first other op,
/// or a value with more than one reader, ends the walk. A scalar scale
/// commutes with a move, so scaling the member's rows equals scaling after
/// the moves, and every value on the walk has one reader, so no other reader
/// sees the unscaled value.
///
/// Composition with the shared ops: they stay on the merged result, and the
/// member's ops fold only when every shared op is itself a scale op, since
/// scalar scales commute. After a shared op that is not a scale (an add of a
/// constant, a Relu) nothing folds: c * f(y) differs from f(c * y), and the
/// member's ops stay on its slice.
OwnScale getOwnScale(Value start, ArrayRef<Operation *> shared,
                     Type elementType) {
  OwnScale own;
  for (Operation *op : shared) {
    std::optional<ScaleStep> step =
        getScaleStep(op, getDataOperand(op)->get(), elementType);
    if (!step)
      return own;
    own.shared.push_back(*step);
  }
  Block *block = start.getParentBlock();
  Value value = start;
  while (value.hasOneUse()) {
    Operation *reader = *value.getUsers().begin();
    if (reader->getBlock() != block)
      break;
    if (!movesElements(reader, value)) {
      std::optional<ScaleStep> step = getScaleStep(reader, value, elementType);
      if (!step)
        break;
      own.ops.push_back({reader, value});
      own.steps.push_back(*step);
    }
    value = reader->getResult(0);
  }
  return own;
}

/// Whether the scales keep a value in range at every step whenever the value
/// before them and the value after them are in range, both in the graph and
/// with the fold (scaleChainStaysInRange, the rule the scale of an attention
/// kernel follows too). The graph rounds to the element type after every
/// step: first the shared scales, then the member's own. With the fold the
/// member's own steps are one factor of the weights, and the shared scales
/// follow. One shrinking step, and a negation next to it, always pass.
bool scalesStayInRange(ArrayRef<ScaleStep> shared, ArrayRef<ScaleStep> own) {
  auto factorOf = [](const ScaleStep &step) {
    return step.divide ? 1.0 / step.factor : step.factor;
  };
  // The graph: shared, then own.
  SmallVector<double> graph;
  for (ArrayRef<ScaleStep> steps : {shared, own})
    for (const ScaleStep &step : steps)
      graph.push_back(factorOf(step));
  // The fold: own as one factor, then shared.
  double ownFactor = 1.0;
  for (const ScaleStep &step : own)
    ownFactor *= factorOf(step);
  // The member's own factor goes into the weights, in front of the sum. Only
  // a factor that does not enlarge them is safe there: with activations
  // [2^64, 2^64, 1], f32 weights [1, -1, 1] and a scale of 2^64 the graph
  // sums to 1 and scales to 2^64, where weights of 2^64 sum infinities.
  if (std::fabs(ownFactor) > 1.0)
    return false;
  SmallVector<double> fold = {ownFactor};
  for (const ScaleStep &step : shared)
    fold.push_back(factorOf(step));
  return scaleChainStaysInRange(graph) && scaleChainStaysInRange(fold);
}

/// A payload with a scale applied, and how each element was rounded.
struct ScaledPayload {
  SmallVector<char> bytes;
  /// The element underflowed: it was rounded in the subnormal range, where
  /// it lost bits or, from a non-zero value, became zero.
  SmallVector<bool> underflowed;
  /// The scaled element is a normal number.
  SmallVector<bool> normal;
};

/// `bytes`, elements of `elementType`, with `steps` applied to every element
/// in order. The arithmetic is in double, which holds the exact product of two
/// f32, f16 or bf16 values (f64 members never fold), and each element is
/// rounded once to `elementType`. A divide divides each element, which rounds
/// once, rather than multiplying it by a rounded reciprocal. Returns nullopt
/// when a finite element would become infinite.
std::optional<ScaledPayload> scalePayload(ArrayRef<char> bytes,
                                          FloatType elementType,
                                          ArrayRef<ScaleStep> steps) {
  const llvm::fltSemantics &semantics = elementType.getFloatSemantics();
  const unsigned bits = elementType.getWidth();
  const size_t elementBytes = elementByteWidth(elementType);
  ScaledPayload scaled;
  scaled.bytes.resize(bytes.size());
  for (size_t at = 0; at < bytes.size(); at += elementBytes) {
    uint64_t raw = 0;
    std::memcpy(&raw, bytes.data() + at, elementBytes);
    APFloat value(semantics, APInt(bits, raw));
    APFloat wide = value;
    bool losesInfo;
    wide.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven,
                 &losesInfo);
    double result = wide.convertToDouble();
    for (const ScaleStep &step : steps)
      result = step.divide ? result / step.factor : result * step.factor;
    APFloat rounded(result);
    APFloat::opStatus status =
        rounded.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    if (value.isFinite() && !rounded.isFinite())
      return std::nullopt;
    scaled.underflowed.push_back((status & APFloat::opUnderflow) ||
                                 (value.isNonZero() && rounded.isZero()));
    scaled.normal.push_back(rounded.isNormal());
    uint64_t out = rounded.bitcastToAPInt().getZExtValue();
    std::memcpy(scaled.bytes.data() + at, &out, elementBytes);
  }
  return scaled;
}

/// Whether every element that underflowed stands next to a normal weight of
/// its output column. An element that is rounded in the subnormal range is
/// off by at most half the smallest subnormal number, which is no more than
/// the rounding of a normal weight (half a unit in its last place), so the
/// column keeps the precision that the fold has everywhere. A column whose
/// weights are all below the normal range has no such weight: there the
/// product of the graph, scaled after the sum, keeps bits that the scaled
/// weights lose (weights of 2^-14 scaled by 2^-11 are zero in f16).
///
/// `weights` holds `columns` output columns: the outermost dimension when
/// `outerColumns`, the innermost otherwise. `bias` has one element for each.
bool underflowIsCovered(const ScaledPayload &weights, const ScaledPayload *bias,
                        size_t columns, bool outerColumns) {
  const size_t count = weights.normal.size();
  if (columns == 0 || count % columns != 0)
    return false;
  SmallVector<bool> hasNormal(columns, false), needsNormal(columns, false);
  for (size_t at = 0; at < count; ++at) {
    size_t column = outerColumns ? at / (count / columns) : at % columns;
    hasNormal[column] = hasNormal[column] || weights.normal[at];
    needsNormal[column] = needsNormal[column] || weights.underflowed[at];
  }
  if (bias)
    for (size_t column = 0; column < columns; ++column)
      needsNormal[column] = needsNormal[column] || bias->underflowed[column];
  for (size_t column = 0; column < columns; ++column)
    if (needsNormal[column] && !hasNormal[column])
      return false;
  return true;
}

/// Erases the op that defines `value` when nothing reads it and it is a
/// constant, an empty tensor or a reciprocal (the factor of a folded scale),
/// and then, in the same way, the ops that define its operands.
void eraseIfDead(Value value, IRRewriter &rewriter) {
  Operation *def = value.getDefiningOp();
  if (!def || !def->use_empty() ||
      !isa<tensor::EmptyOp, ConstantOp, ReciprocalOp>(def))
    return;
  SmallVector<Value> inputs(def->getOperands());
  rewriter.eraseOp(def);
  for (Value input : inputs)
    eraseIfDead(input, rewriter);
}

/// Removes a folded scale op: its readers read its data instead.
void eraseFolded(const FoldedOp &folded, IRRewriter &rewriter) {
  rewriter.replaceAllUsesWith(folded.op->getResult(0), folded.data);
  SmallVector<Value> inputs(folded.op->getOperands());
  rewriter.eraseOp(folded.op);
  for (Value input : inputs)
    eraseIfDead(input, rewriter);
}

/// Merges `group` (two or more members, in block order). Returns false,
/// leaving the IR unchanged, when a weight or bias cannot be read.
///
/// The merge leaves no pointwise work on a slice that the member's own kernel
/// would have computed once. The ops that every member applies the same way
/// run on the merged result. A member's own multiply, divide or negate by a
/// scalar constant (getOwnScale), also behind reshapes and transposes of its
/// result, is folded into its rows of the merged weights and bias. On a slice
/// it could not be the epilogue of the merged op, whose epilogue keeps the
/// merged shape, and a reader would recompute it on every reload of the
/// slice. The ops after a member's folded ones stay on its slice, unless
/// every member then applies them the same way.
///
///   %q = hip.gemm ins(%x, %wq, %bq)       %w = hip.constant (wq * c | wk / d)
///   %e = tensor.expand_shape %q           %b = hip.constant (bq * c | bk / d)
///   %s = hip.mul ins(%e, %c)        ->    %m = hip.gemm ins(%x, %w, %b)
///   %k = hip.gemm ins(%x, %wk, %bk)       %q = tensor.extract_slice %m[0]
///   %r = hip.reciprocal ins(%d)           %e = tensor.expand_shape %q
///   %t = hip.mul ins(%k, %r)              %t = tensor.extract_slice %m[Nq]
bool mergeGroup(const Group &group, IRRewriter &rewriter,
                DominanceInfo &dominance) {
  // Copies: op accessors are non-const.
  Sibling first = group.members.front();
  const int64_t k = first.k;
  Type elementType = first.elementType;
  const bool nbits = first.kind == Kind::NBits;

  SmallVector<int64_t> widths;
  int64_t totalN = 0;
  for (const Sibling &s : group.members) {
    widths.push_back(s.n);
    totalN += s.n;
  }

  // The number of leading epilogue ops that run once on the merged result,
  // where the kernel of the wide op takes them as its epilogue. Left on the
  // slices they would each run in the kernel of a reader, and a reader that is
  // not an anchor would copy the slice first.
  auto sharedEpilogueLength =
      [&](ArrayRef<SmallVector<Operation *>> epilogues) {
        size_t common =
            hoistablePrefix(epilogues.front(), commonEpilogueLength(epilogues),
                            first.op, dominance);
        return splitKEpiloguePrefix(epilogues.front(), common, first, totalN);
      };
  SmallVector<SmallVector<Operation *>> epilogues;
  for (const Sibling &s : group.members)
    epilogues.push_back(getEpilogue(s.op->getResult(0), s.op->getBlock()));
  const size_t shared = sharedEpilogueLength(epilogues);

  // Each member's payloads, with its own scale folded in. Packed nbits
  // weights take no scale.
  const size_t elementBytes = elementByteWidth(elementType);
  SmallVector<SmallVector<char>> weightPayloads, biasPayloads, scalesPayloads;
  SmallVector<SmallVector<FoldedOp>> folded;
  for (Sibling s : group.members) {
    FailureOr<SmallVector<char>> weights =
        readPayload(s.weights, nbits ? 1 : elementBytes);
    if (failed(weights))
      return false;
    std::optional<SmallVector<char>> bias;
    if (s.bias) {
      FailureOr<SmallVector<char>> bytes = readPayload(s.bias, elementBytes);
      if (failed(bytes))
        return false;
      bias = std::move(*bytes);
    }
    if (s.scales) {
      FailureOr<SmallVector<char>> bytes = readPayload(
          s.scales,
          elementByteWidth(
              cast<RankedTensorType>(s.scales.getType()).getElementType()));
      if (failed(bytes))
        return false;
      scalesPayloads.push_back(std::move(*bytes));
    }
    folded.emplace_back();
    // An f64 member keeps its scale: the scaled weights are computed in
    // double, which rounds an f64 product before its underflow can be seen
    // (a weight of 3 * 2^-1022 scaled by 2^-53 becomes 2^-1073, a third too
    // high), and no kernel takes an f64 member, so the fold would buy
    // nothing.
    if (!nbits && !elementType.isF64()) {
      ArrayRef<Operation *> sharedOps =
          ArrayRef(epilogues[folded.size() - 1]).take_front(shared);
      Value start = sharedOps.empty() ? s.op->getResult(0)
                                      : sharedOps.back()->getResult(0);
      OwnScale own = getOwnScale(start, sharedOps, elementType);
      auto floatType = cast<FloatType>(elementType);
      std::optional<ScaledPayload> scaledWeights, scaledBias;
      // One rule for the fold (docs/design/rocmlir-fusion.md, "Folding a
      // member's scale"): the factors are finite and non-zero as the graph
      // computes them (getScaleStep), the scales keep a value in range at
      // every step (scalesStayInRange), no weight or bias overflows
      // (scalePayload), and one that underflows has a normal weight in its
      // output column (underflowIsCovered). Otherwise the member keeps its
      // ops.
      if (!own.ops.empty() && scalesStayInRange(own.shared, own.steps))
        scaledWeights = scalePayload(*weights, floatType, own.steps);
      if (scaledWeights && bias)
        scaledBias = scalePayload(*bias, floatType, own.steps);
      // N is the outermost dim of a transposed weight and of a conv filter.
      if (scaledWeights && (!bias || scaledBias) &&
          underflowIsCovered(*scaledWeights, bias ? &*scaledBias : nullptr,
                             static_cast<size_t>(s.n),
                             s.transB || s.kind == Kind::Conv)) {
        weights = std::move(scaledWeights->bytes);
        if (bias)
          bias = std::move(scaledBias->bytes);
        folded.back() = std::move(own.ops);
      }
    }
    weightPayloads.push_back(std::move(*weights));
    if (bias)
      biasPayloads.push_back(std::move(*bias));
  }

  // The merged weight (and scales for nbits) bytes and types.
  auto firstWeightType = cast<RankedTensorType>(first.weights.getType());
  RankedTensorType mergedWeightType, mergedScalesType;
  SmallVector<char> mergedWeightBytes, mergedScalesBytes, mergedBiasBytes;
  if (nbits) {
    mergedWeightBytes = appendPayloads(weightPayloads);
    mergedScalesBytes = appendPayloads(scalesPayloads);
    mergedWeightType = growOuter(firstWeightType, first.n, totalN);
    mergedScalesType = growOuter(cast<RankedTensorType>(first.scales.getType()),
                                 first.n, totalN);
  } else {
    // N is the outermost dim of a transposed weight and of a conv filter, so
    // those append; a [K, N] weight interleaves its rows.
    const bool outerN = first.transB || first.kind == Kind::Conv;
    mergedWeightBytes =
        outerN ? appendPayloads(weightPayloads)
               : concatAlongN(weightPayloads, widths, k, elementBytes);
    mergedWeightType = outerN ? growOuter(firstWeightType, first.n, totalN)
                              : RankedTensorType::get({k, totalN}, elementType);
    if (group.hasBias)
      mergedBiasBytes = concatAlongN(biasPayloads, widths, 1, elementBytes);
  }

  auto resultType = cast<RankedTensorType>(first.op->getResult(0).getType());
  // A convolution's N is its channel dim; the others' is the last dim.
  const int64_t sliceDim =
      first.kind == Kind::Conv ? 1 : resultType.getRank() - 1;
  SmallVector<int64_t> mergedShape(resultType.getShape());
  mergedShape[sliceDim] = totalN;
  auto mergedResultType = RankedTensorType::get(mergedShape, elementType);

  // The first sibling's position: the shared context and activation dominate
  // it, and no sibling's result is needed before its own position.
  rewriter.setInsertionPoint(first.op);
  Location loc = first.op->getLoc();
  Value mergedWeights =
      createConstant(rewriter, loc, mergedWeightType, mergedWeightBytes);
  Value mergedScales, mergedBias;
  if (nbits)
    mergedScales =
        createConstant(rewriter, loc, mergedScalesType, mergedScalesBytes);
  if (group.hasBias)
    mergedBias = createConstant(rewriter, loc,
                                RankedTensorType::get({totalN}, elementType),
                                mergedBiasBytes);

  // The dynamic dims are the activation's batch and M dims, which every
  // sibling's init already carries.
  auto firstInit = first.init.getDefiningOp<tensor::EmptyOp>();
  Value init = tensor::EmptyOp::create(rewriter, loc, mergedResultType,
                                       firstInit.getDynamicSizes());

  // The activation from the op, not the group: an earlier merge may have
  // replaced it with a slice.
  SmallVector<Value> operands{first.ctx, first.op->getOperand(1),
                              mergedWeights};
  if (mergedScales)
    operands.push_back(mergedScales);
  if (mergedBias)
    operands.push_back(mergedBias);
  operands.push_back(init);

  NamedAttrList attrs(first.op->getAttrs());
  if (nbits)
    attrs.set("N", rewriter.getI64IntegerAttr(totalN));
  Operation *merged =
      rewriter.create(loc, first.op->getName().getIdentifier(), operands,
                      TypeRange{mergedResultType}, attrs.getAttrs());
  if (group.markDerived)
    convfusion::markDerived(merged);

  // The folded scales are in the weights now. Without them the members may
  // share more ops (a member's scale before a Relu that every member applies),
  // so the shared epilogue is taken again; it still starts with the ops shared
  // before, which no fold changed.
  // Last first: a folded op's data may be the result of the one before it.
  for (ArrayRef<FoldedOp> ops : folded)
    for (const FoldedOp &op : llvm::reverse(ops))
      eraseFolded(op, rewriter);
  epilogues.clear();
  for (const Sibling &s : group.members)
    epilogues.push_back(getEpilogue(s.op->getResult(0), s.op->getBlock()));
  const size_t common = sharedEpilogueLength(epilogues);
  Value mergedValue = merged->getResult(0);
  for (Operation *op : ArrayRef(epilogues.front()).take_front(common)) {
    OpOperand *data = getDataOperand(op);
    auto dps = cast<DestinationStyleOpInterface>(op);
    Operation *clone = rewriter.clone(*op);
    {
      // The clone's scalar constants are cloned too: those of the first
      // member may come after the insertion point.
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(clone);
      for (OpOperand *input : dps.getDpsInputOperands()) {
        unsigned index = input->getOperandNumber();
        if (input == data)
          clone->setOperand(index, mergedValue);
        else if (auto constant = input->get().getDefiningOp<ConstantOp>())
          clone->setOperand(
              index, rewriter.clone(*constant.getOperation())->getResult(0));
      }
      clone->setOperand(dps.getDpsInitsMutable()[0].getOperandNumber(),
                        tensor::EmptyOp::create(rewriter, loc, mergedResultType,
                                                firstInit.getDynamicSizes()));
    }
    clone->getResult(0).setType(mergedResultType);
    mergedValue = clone->getResult(0);
  }

  const int64_t rank = mergedResultType.getRank();
  // Slice sizes of the dims other than the sliced one: static dims as
  // attributes, dynamic ones read back from the merged result.
  SmallVector<OpFoldResult> baseSizes;
  for (int64_t dim : llvm::seq<int64_t>(rank)) {
    if (dim == sliceDim)
      baseSizes.push_back(rewriter.getIndexAttr(totalN));
    else if (mergedResultType.isDynamicDim(dim))
      baseSizes.push_back(
          tensor::DimOp::create(rewriter, loc, merged->getResult(0), dim)
              .getResult());
    else
      baseSizes.push_back(
          rewriter.getIndexAttr(mergedResultType.getDimSize(dim)));
  }
  int64_t offset = 0;
  for (auto [index, member] : llvm::enumerate(group.members)) {
    Sibling s = member;
    auto sliceType = cast<RankedTensorType>(s.op->getResult(0).getType());
    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    offsets[sliceDim] = rewriter.getIndexAttr(offset);
    SmallVector<OpFoldResult> sizes(baseSizes);
    sizes[sliceDim] = rewriter.getIndexAttr(s.n);
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    Value slice =
        tensor::ExtractSliceOp::create(rewriter, s.op->getLoc(), sliceType,
                                       mergedValue, offsets, sizes, strides);
    // The slice replaces the end of the member's merged epilogue, or the
    // member itself when it has none. The member's epilogue ops, last first,
    // then have no readers left.
    ArrayRef<Operation *> sharedOps =
        ArrayRef(epilogues[index]).take_front(common);
    Value end =
        sharedOps.empty() ? s.op->getResult(0) : sharedOps.back()->getResult(0);
    rewriter.replaceAllUsesWith(end, slice);
    for (Operation *op : llvm::reverse(sharedOps)) {
      SmallVector<Value> inputs(op->getOperands());
      rewriter.eraseOp(op);
      for (Value input : inputs)
        if (Operation *def = input.getDefiningOp();
            def && isa<tensor::EmptyOp, ConstantOp>(def) && def->use_empty())
          rewriter.eraseOp(def);
    }
    rewriter.eraseOp(s.op);
    for (Value dead :
         {s.init, static_cast<Value>(s.weights.getResult()),
          s.bias ? static_cast<Value>(s.bias.getResult()) : Value(),
          s.scales ? static_cast<Value>(s.scales.getResult()) : Value()})
      if (dead && dead.use_empty())
        rewriter.eraseOp(dead.getDefiningOp());
    offset += s.n;
  }
  return true;
}

/// Whether `value` has one reader and that reader, past fusable views and
/// pointwise ops that each have one reader, is an anchor that reads it as data.
/// The anchor fusion then reads the slice in place: as a view of the anchor's
/// operand, or inside the prologue module the pointwise ops become. Any other
/// reader, a graph output included, would copy the slice.
///
/// The path stays in `block`, which the anchor fusion plans. Each pointwise op
/// takes the slice as an input, and its other tensor inputs (a bias, say) must
/// be static: the prologue module takes them as kernel inputs. The anchor must
/// read the slice as a data root (a filter, bias or gemm C is not) and have
/// only static operands, since the anchor fusion outlines no anchor with a
/// dynamic operand.
///
/// Every value on the path, and every tensor the pointwise ops add, is a
/// kernel input or output, so its type must be one the kernel can carry.
bool readByKernel(Value value, Block *block) {
  // The prologue is planned as modules of pointwise ops. A broadcast or a
  // slice stays outside a module, so it ends one and its result starts the
  // next. Each module records the tensors it loads and its largest result:
  // the anchor fusion refuses a prologue whose full-size loads, repeated on
  // every reload of the operand, cost more than computing it once in a kernel
  // of its own, and then the slice is copied. A module of several inputs
  // needs the ops that form it to start from an empty destination.
  struct Module {
    SmallVector<Value> loads;
    int64_t resultSize = 0;
    bool fixedInit = false;
  };
  SmallVector<Module> modules(1);
  modules.back().loads.push_back(value);
  auto numElements = [](Value v) {
    return cast<ShapedType>(v.getType()).getNumElements();
  };
  if (!isKernelIOValue(value))
    return false;
  while (value.hasOneUse()) {
    OpOperand &use = *value.use_begin();
    Operation *reader = use.getOwner();
    if (reader->getBlock() != block)
      return false;
    for (Value operand : reader->getOperands())
      if (auto type = dyn_cast<TensorType>(operand.getType());
          type && !type.hasStaticShape())
        return false;
    if (isAnchorOp(reader)) {
      auto dps = dyn_cast<DestinationStyleOpInterface>(reader);
      if (dps && dps.isDpsInit(&use))
        return false;
      bool dataRoot =
          llvm::any_of(getInputRoots(reader), [&](std::pair<Value, bool> root) {
            return root.first == value && root.second;
          });
      if (!dataRoot)
        return false;
      if (!isKernelIOValue(reader->getResult(0)))
        return false;
      // The planner takes the modules from the anchor outwards, each module's
      // loads repeating on every reload of the ones nearer the anchor.
      modules.back().resultSize =
          std::max(modules.back().resultSize, numElements(value));
      int64_t reloads = estimateActivationReloads(reader);
      int64_t fullSizeLoads = 1;
      for (const Module &module : llvm::reverse(modules)) {
        if (module.loads.size() == 1)
          continue;
        if (module.fixedInit)
          return false;
        int64_t moduleLoads =
            countFullSizeLoads(module.loads, module.resultSize);
        if (!fitsPrologueLoadBudget(fullSizeLoads, moduleLoads, reloads))
          return false;
        fullSizeLoads += moduleLoads - 1;
      }
      return true;
    }
    if (std::optional<ViewKind> kind = getFusableViewKind(reader)) {
      // A view the kernel cannot absorb, an expand to a shape computed at run
      // time, is copied, and so is the slice it reads.
      if (reader->getNumResults() != 1 || !getDataInputs(reader, Value()))
        return false;
      if (*kind == ViewKind::Broadcast || *kind == ViewKind::Slice) {
        modules.back().resultSize =
            std::max(modules.back().resultSize, numElements(value));
        modules.emplace_back();
        modules.back().loads.push_back(reader->getResult(0));
      }
    } else if (isFusablePointwise(reader) && isTosaLowerableInKernel(reader)) {
      // Other tensor inputs (a bias, an attention mask) become kernel inputs
      // of the prologue module, so the slice need not be their only tensor.
      auto dps = dyn_cast<DestinationStyleOpInterface>(reader);
      if (reader->getNumResults() != 1 || !dps || dps.isDpsInit(&use))
        return false;
      Module &module = modules.back();
      // The context is a DPS input too, but loads nothing.
      for (Value input : dps.getDpsInputs()) {
        if (!isa<ShapedType>(input.getType()) || input == value ||
            isInlineScalarConstant(input))
          continue;
        if (!isKernelIOValue(input))
          return false;
        module.loads.push_back(input);
      }
      // The elementwise module takes only ops whose init is a tensor.empty.
      module.fixedInit |= llvm::any_of(dps.getDpsInits(), [](Value init) {
        return !init.getDefiningOp<tensor::EmptyOp>();
      });
      module.resultSize =
          std::max(module.resultSize, numElements(reader->getResult(0)));
    } else {
      return false;
    }
    value = reader->getResult(0);
    if (!isKernelIOValue(value))
      return false;
  }
  return false;
}

/// The second reader rule, for a conv: the value at the end of the pointwise
/// ops that follow \p result (\p chain of them; the merged conv takes them as
/// its epilogue, see settleSharedReaders) is read only by anchors, each
/// directly and as data, and by channel concats of a batch of 1. A slice with
/// one reader that is an anchor is read in place. Any other is copied, once
/// per concat and, when several anchors read it, once per anchor: one
/// contiguous span each, since the slice is a channel range of a batch-1
/// tensor. False for any other kind of reader (a graph output, a view, an op
/// that is not an anchor), whose copy is not such a span.
bool hasSharedReaders(Value result, Block *block, size_t &chain) {
  SmallVector<Operation *> epilogue = getEpilogue(result, block);
  chain = epilogue.size();
  Value end = epilogue.empty() ? result : epilogue.back()->getResult(0);
  if (end.use_empty() || !isKernelIOValue(end) ||
      !convfusion::isStaticRank4(end.getType()) ||
      cast<RankedTensorType>(end.getType()).getDimSize(0) != 1)
    return false;
  for (OpOperand &use : end.getUses()) {
    Operation *reader = use.getOwner();
    if (reader->getBlock() != block)
      return false;
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(reader)) {
      if (insert.getSource() != end || insert.getDest() == end ||
          !convfusion::channelBlockOffset(insert))
        return false;
      continue;
    }
    if (auto concat = dyn_cast<ConcatOp>(reader)) {
      if (concat.getAxis() != 1)
        return false;
      continue;
    }
    auto dps = dyn_cast<DestinationStyleOpInterface>(reader);
    if (!isAnchorOp(reader) || (dps && dps.isDpsInit(&use)) ||
        !isKernelIOValue(reader->getResult(0)))
      return false;
    for (Value operand : reader->getOperands())
      if (auto type = dyn_cast<TensorType>(operand.getType());
          type && !type.hasStaticShape())
        return false;
    if (llvm::none_of(getInputRoots(reader), [&](std::pair<Value, bool> root) {
          return root.first == end && root.second;
        }))
      return false;
  }
  return true;
}

bool sameGroup(const Group &group, Operation *op, const Sibling &s) {
  const Sibling &first = group.members.front();
  return group.kind == op->getName() && group.ctx == s.ctx &&
         group.hasBias == static_cast<bool>(s.bias) &&
         sameActivation(group.activation, s.activation) && first.k == s.k &&
         first.elementType == s.elementType && first.transB == s.transB &&
         first.sharedAttrs == s.sharedAttrs;
}

// Match wrap_hipblasLtMatmul's single-row fp16 GEMV gate so the default
// pipeline only merges projections that benefit from a wide GEMV launch.
constexpr int64_t kDecodeGemvMaxK = 8192;
constexpr int64_t kDecodeGemvMaxN = 16384;
constexpr int64_t kDecodeGemvNAlign = 8;

/// True when the outer extents (everything before K) guarantee M > 1 at
/// runtime (a static multi-row graph, or a fixed batch > 1). A single-row
/// slice is never produced for such shapes, so merging without kernel readers
/// would only add strided copies.
bool isStaticMultiRow(RankedTensorType type) {
  bool gtOne = false;
  for (int64_t dim : type.getShape().drop_back()) {
    if (dim == 0)
      return false;
    if (!ShapedType::isDynamic(dim) && dim > 1)
      gtOne = true;
  }
  return gtOne;
}

int64_t groupTotalN(const Group &group) {
  int64_t total = 0;
  for (const Sibling &s : group.members)
    total += s.n;
  return total;
}

/// Settles the members of \p group that joined by their shared readers.
/// Such a member stays only when every pointwise op up to its readers moves
/// onto the merged result: an op left on its slice would run in a kernel of
/// its own and copy the slice. Nothing is priced. A group whose merged
/// result or filter would reach 2^31 bytes loses its shared-reader members.
/// Returns false when fewer than \p minSiblings members are left.
bool settleSharedReaders(Group &group, int64_t minSiblings,
                         DominanceInfo &dominance, bool verbose) {
  auto isShared = [](const Sibling &s) { return s.sharedReaders; };
  auto enough = [&] {
    return static_cast<int64_t>(group.members.size()) >= minSiblings;
  };
  while (enough() && llvm::any_of(group.members, isShared)) {
    SmallVector<SmallVector<Operation *>> epilogues;
    for (const Sibling &s : group.members)
      epilogues.push_back(getEpilogue(s.op->getResult(0), s.op->getBlock()));
    const size_t common =
        hoistablePrefix(epilogues.front(), commonEpilogueLength(epilogues),
                        group.members.front().op, dominance);
    auto *leaves = llvm::find_if(group.members, [&](const Sibling &s) {
      return s.sharedReaders && s.readerChain != common;
    });
    if (leaves != group.members.end()) {
      group.members.erase(leaves);
      continue;
    }
    int64_t resultBytes = 0, filterBytes = 0, channels = 0;
    for (Sibling s : group.members) { // a copy: op accessors are non-const
      resultBytes += convfusion::tensorBytes(s.op->getResult(0).getType());
      filterBytes += convfusion::tensorBytes(s.weights.getType());
      channels += s.n;
    }
    const bool fits = convfusion::fitsKernelOffsets(resultBytes) &&
                      convfusion::fitsKernelOffsets(filterBytes);
    if (verbose)
      llvm::errs() << "[sibling-merge] " << group.members.size() << " convs of "
                   << group.members.front().k << " channels as one of "
                   << channels << ", "
                   << llvm::count_if(group.members, isShared)
                   << " with shared readers: "
                   << (fits ? "merged" : "kept (above the kernel offset range)")
                   << "\n";
    if (!fits)
      llvm::erase_if(group.members, isShared);
    break;
  }
  return enough();
}

struct MergeSiblingMatmulsPass
    : public impl::MergeSiblingMatmulsPassBase<MergeSiblingMatmulsPass> {
  using MergeSiblingMatmulsPassBase::MergeSiblingMatmulsPassBase;

  void runOnOperation() override {
    // Groups per block, in block order of their first member.
    llvm::MapVector<Block *, SmallVector<Group>> blocks;
    auto consider = [&](Operation *op) {
      if (decodeGemvOnly && !isa<MatmulOp>(op))
        return;
      std::optional<Sibling> sibling = asSibling(op);
      if (!sibling)
        return;
      if (decodeGemvOnly) {
        auto aType = cast<RankedTensorType>(sibling->activation.getType());
        if (!sibling->elementType.isF16() || sibling->transB ||
            sibling->k > kDecodeGemvMaxK || sibling->n > kDecodeGemvMaxN ||
            sibling->n % kDecodeGemvNAlign != 0 || isStaticMultiRow(aType) ||
            !sibling->weights->hasOneUse())
          return;
      }
      if (requireKernelReaders &&
          !readByKernel(op->getResult(0), op->getBlock())) {
        if (!sharedReaders || sibling->kind != Kind::Conv)
          return;
        if (!hasSharedReaders(op->getResult(0), op->getBlock(),
                              sibling->readerChain))
          return;
        sibling->sharedReaders = true;
      }
      SmallVector<Group> &groups = blocks[op->getBlock()];
      for (Group &group : groups) {
        if (sameGroup(group, op, *sibling) &&
            (!decodeGemvOnly ||
             groupTotalN(group) + sibling->n <= kDecodeGemvMaxN)) {
          group.members.push_back(*sibling);
          return;
        }
      }
      groups.push_back(Group{op->getName(),
                             sibling->ctx,
                             sibling->activation,
                             static_cast<bool>(sibling->bias),
                             {*sibling},
                             markDerived && sibling->kind == Kind::Conv});
    };
    func::FuncOp funcOp = getOperation();
    if (requireKernelReaders) {
      // The anchor fusion plans only the entry block of main_graph. Elsewhere
      // no kernel reads a slice in place, so a merge would only add copies.
      if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
        return;
      for (Operation &op : funcOp.getBody().front())
        consider(&op);
    } else {
      funcOp.walk(consider);
    }

    IRRewriter rewriter(&getContext());
    DominanceInfo dominance(funcOp);
    for (auto &[block, groups] : blocks)
      for (Group &group : groups)
        if (static_cast<int64_t>(group.members.size()) >= minSiblings &&
            (!sharedReaders ||
             settleSharedReaders(group, minSiblings, dominance, verbose)))
          (void)mergeGroup(group, rewriter, dominance);
  }
};

} // namespace
} // namespace mlir::hip
