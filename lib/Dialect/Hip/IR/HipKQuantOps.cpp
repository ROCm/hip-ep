/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.quantize_q8_1, hip.skip_rms_norm_q8_1, hip.kquant_matmul,
// hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1, the routed
// hip.kquant_mul_mat_id_*, hip.moe_route and hip.token_major_gqa: their
// destinations, memory effects and verifiers.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "hip/moe_route_abi.h"

#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include "hip/row_program_abi.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::hip;

namespace {

using MemoryEffect = SideEffects::EffectInstance<MemoryEffects::Effect>;

bool isTensorMode(Value value) {
  return isa<RankedTensorType>(value.getType());
}

bool areCompatibleDimensions(int64_t lhs, int64_t rhs) {
  return ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) || lhs == rhs;
}

bool hasIdentityMemRefLayout(Value value) {
  auto memref = dyn_cast<MemRefType>(value.getType());
  return !memref || memref.getLayout().isIdentity();
}

/// The runtime entry points take bare pointers, so every operand is a tensor
/// or every operand is a memref, and a tensor op has one result per init.
LogicalResult verifyDpsMode(Operation *operation) {
  auto dpsOperation = cast<DestinationStyleOpInterface>(operation);
  SmallVector<Value> dataOperands;
  for (Value operand : operation->getOperands()) {
    if (isa<RankedTensorType, MemRefType>(operand.getType()))
      dataOperands.push_back(operand);
  }
  const bool tensorMode = isTensorMode(dataOperands.front());
  for (Value operand : dataOperands) {
    if (isTensorMode(operand) != tensorMode) {
      return operation->emitOpError(
          "requires all data operands to be tensors or all to be memrefs");
    }
  }

  OperandRange inits = dpsOperation.getDpsInits();
  if (!tensorMode) {
    if (operation->getNumResults() != 0)
      return operation->emitOpError("requires zero results in memref mode");
    return success();
  }
  if (operation->getNumResults() != inits.size())
    return operation->emitOpError("requires one tensor result per output init");
  for (auto [result, init] : llvm::zip(operation->getResults(), inits)) {
    if (result.getType() != init.getType()) {
      return operation->emitOpError(
          "requires tensor result types to match the output init types");
    }
  }
  return success();
}

void emitDpsMemoryEffects(Operation *operation,
                          SmallVectorImpl<MemoryEffect> &effects) {
  auto dpsOperation = cast<DestinationStyleOpInterface>(operation);
  for (OpOperand *operand : dpsOperation.getDpsInputOperands()) {
    if (isa<MemRefType>(operand->get().getType())) {
      effects.emplace_back(MemoryEffects::Read::get(), operand,
                           SideEffects::DefaultResource::get());
    }
  }
  for (OpOperand &operand : dpsOperation.getDpsInitsMutable()) {
    if (isa<MemRefType>(operand.get().getType())) {
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
    }
  }
}

FailureOr<int64_t> getQ8RowBytes(Operation *operation, int64_t k) {
  int64_t byteCount = 0;
  if (llvm::MulOverflow(k / kquant::kQ8_1BlockElements, kquant::kQ8_1BlockBytes,
                        byteCount)) {
    operation->emitOpError("Q8_1 row byte cardinality overflows int64");
    return failure();
  }
  return byteCount;
}

/// Gate and up formats a fused SwiGLU kernel reads
/// (kquant::isSwiGluFormatPair).
LogicalResult verifySwiGluFormatPair(Operation *operation, StringRef gate,
                                     StringRef up) {
  std::optional<kquant::Format> gateFormat = kquant::parseFormat(gate);
  std::optional<kquant::Format> upFormat = kquant::parseFormat(up);
  if (!gateFormat || !upFormat ||
      !kquant::isSwiGluFormatPair(*gateFormat, *upFormat))
    return operation->emitOpError()
           << "has no fused kernel for gate format '" << gate
           << "' with up format '" << up << "'";
  return success();
}

FailureOr<int64_t> getPackedByteCount(Operation *operation, int64_t rows,
                                      int64_t k, StringRef format,
                                      StringRef operandName) {
  std::optional<kquant::Format> packedFormat = kquant::parseFormat(format);
  if (!packedFormat) {
    operation->emitOpError() << "requires a known " << operandName
                             << " format, not '" << format << "'";
    return failure();
  }
  std::optional<int64_t> bytes = kquant::getPackedBytes(*packedFormat, rows, k);
  if (!bytes) {
    operation->emitOpError()
        << "requires K to be a whole number of " << format << " blocks and "
        << operandName << " byte cardinality to fit in int64";
    return failure();
  }
  return *bytes;
}

/// The activation's leading dimensions are the output's, and static ones are
/// positive.
LogicalResult verifyRowPrefix(Operation *operation, ShapedType activation,
                              ShapedType output) {
  for (int64_t dimension = 0; dimension < activation.getRank() - 1;
       ++dimension) {
    const int64_t extent = activation.getDimSize(dimension);
    if (!areCompatibleDimensions(extent, output.getDimSize(dimension))) {
      return operation->emitOpError()
             << "requires output dimension " << dimension
             << " to match the activation";
    }
    if (!ShapedType::isDynamic(extent) && extent <= 0) {
      return operation->emitOpError(
          "requires static activation dimensions to be positive");
    }
  }
  return success();
}

LogicalResult verifyQ8Activation(Operation *operation, ShapedType type,
                                 int64_t k) {
  FailureOr<int64_t> rowBytes = getQ8RowBytes(operation, k);
  if (failed(rowBytes))
    return failure();
  if (type.getShape().back() != *rowBytes) {
    return operation->emitOpError()
           << "requires the Q8_1 innermost dimension to be " << *rowBytes
           << " bytes for K=" << k;
  }
  return success();
}

LogicalResult verifyPackedWeights(Operation *operation, ShapedType type,
                                  int64_t n, int64_t k, StringRef format,
                                  StringRef name,
                                  std::optional<int64_t> rowOffset = {}) {
  if (!type.getElementType().isUnsignedInteger(8) || type.getRank() != 1 ||
      !type.hasStaticShape()) {
    return operation->emitOpError()
           << "requires a statically shaped rank-1 ui8 " << name;
  }
  FailureOr<int64_t> expectedBytes =
      getPackedByteCount(operation, n, k, format, name);
  if (failed(expectedBytes))
    return failure();
  if (!rowOffset) {
    if (type.getNumElements() != *expectedBytes) {
      return operation->emitOpError()
             << name << " has " << type.getNumElements() << " bytes but "
             << format << " [" << n << ", " << k << "] has " << *expectedBytes;
    }
    return success();
  }
  // Rows from rowOffset of a weight of whole rows, more of them for a part
  // of a fused projection's weight.
  const int64_t rowBytes = *expectedBytes / n;
  int64_t rows = 0;
  if (*rowOffset < 0 || type.getNumElements() % rowBytes != 0 ||
      llvm::AddOverflow(*rowOffset, n, rows) ||
      type.getNumElements() / rowBytes < rows) {
    return operation->emitOpError()
           << name << " has " << type.getNumElements() << " bytes, not rows "
           << *rowOffset << " to " << rows << " of " << format << " [" << n
           << ", " << k << "] (" << *expectedBytes << " bytes)";
  }
  return success();
}

/// What the routed products share: a ui8 Q8_1 activation [1, T, R, bytes],
/// i32 expert ids [1, 1, T, S] and an f32 output [1, T | 1, ..., N] of the
/// same tokens, S a multiple of R, and E positive.
LogicalResult verifyRoutedOperands(Operation *operation, Value activation,
                                   Value expertIds, Value output, int64_t k,
                                   int64_t n, int64_t expertCount,
                                   bool weightedSum) {
  auto activationType = cast<ShapedType>(activation.getType());
  auto idsType = cast<ShapedType>(expertIds.getType());
  auto outputType = cast<ShapedType>(output.getType());
  if (!activationType.getElementType().isUnsignedInteger(8) ||
      !idsType.getElementType().isInteger(32) ||
      !outputType.getElementType().isF32())
    return operation->emitOpError(
        "requires a ui8 Q8_1 activation, i32 expert ids and an f32 output");
  if (activationType.getRank() != 4 || idsType.getRank() != 4 ||
      outputType.getRank() != 4)
    return operation->emitOpError("requires rank-4 operands");
  if (n <= 0 || expertCount <= 0)
    return operation->emitOpError("requires positive N and expert_count");
  if (failed(verifyQ8Activation(operation, activationType, k)))
    return failure();
  const int64_t tokens = activationType.getDimSize(1);
  const int64_t routes = activationType.getDimSize(2);
  const int64_t selected = idsType.getDimSize(3);
  if (activationType.getDimSize(0) != 1 || idsType.getDimSize(0) != 1 ||
      idsType.getDimSize(1) != 1 || outputType.getDimSize(0) != 1 ||
      !areCompatibleDimensions(idsType.getDimSize(2), tokens))
    return operation->emitOpError(
        "requires an activation [1, T, R, bytes] and expert ids [1, 1, T, S]");
  if (!ShapedType::isDynamic(selected) && !ShapedType::isDynamic(routes) &&
      (routes <= 0 || selected % routes != 0))
    return operation->emitOpError(
        "requires the selected routes to be a multiple of the activation's");
  if (weightedSum
          ? (outputType.getDimSize(1) != 1 ||
             !areCompatibleDimensions(outputType.getDimSize(2), tokens) ||
             !areCompatibleDimensions(routes, selected))
          : (!areCompatibleDimensions(outputType.getDimSize(1), tokens) ||
             !areCompatibleDimensions(outputType.getDimSize(2), selected)))
    return operation->emitOpError()
           << "requires an output "
           << (weightedSum ? "[1, 1, T, N] and a row per route"
                           : "[1, T, S, N]");
  if (outputType.getDimSize(3) != n)
    return operation->emitOpError(
        "requires the output's innermost dimension to be N");
  return success();
}

} // namespace

// The output, then the quantized output when there is one: operands next to
// each other.
#define DEFINE_Q8_OUT_DPS_METHODS(OpType)                                      \
  MutableOperandRange OpType::getDpsInitsMutable() {                           \
    return MutableOperandRange(getOperation(),                                 \
                               getOutputMutable().getOperandNumber(),          \
                               getQuantizedOutput() ? 2 : 1);                  \
  }                                                                            \
  void OpType::getEffects(SmallVectorImpl<MemoryEffect> &effects) {            \
    emitDpsMemoryEffects(getOperation(), effects);                             \
  }

#define DEFINE_DPS_METHODS(OpType, Inits)                                      \
  MutableOperandRange OpType::getDpsInitsMutable() { return Inits(); }         \
  void OpType::getEffects(SmallVectorImpl<MemoryEffect> &effects) {            \
    emitDpsMemoryEffects(getOperation(), effects);                             \
  }

DEFINE_DPS_METHODS(QuantizeQ8_1Op, getOutputMutable)
DEFINE_DPS_METHODS(QuantizeQ8_1RowScaledOp, getOutputsMutable)
DEFINE_DPS_METHODS(SkipRmsNormQ8_1Op, getOutputsMutable)
DEFINE_DPS_METHODS(RmsNormQ8_1Op, getOutputMutable)
DEFINE_DPS_METHODS(RowProgramOp, getOutputsMutable)
DEFINE_DPS_METHODS(KQuantMatmulOp, getOutputMutable)
DEFINE_Q8_OUT_DPS_METHODS(KQuantMatmulQ8_1Op)
DEFINE_DPS_METHODS(KQuantMatmulQ8_1PartsOp, getOutputsMutable)
DEFINE_Q8_OUT_DPS_METHODS(KQuantSwigluQ8_1Op)
DEFINE_Q8_OUT_DPS_METHODS(KQuantMulMatIdQ8_1Op)
DEFINE_Q8_OUT_DPS_METHODS(KQuantMulMatIdSwigluQ8_1Op)
DEFINE_DPS_METHODS(KQuantMulMatIdWeightedSumQ8_1Op, getOutputMutable)
DEFINE_DPS_METHODS(GatedDeltaNetGgmlOp, getOutputMutable)
DEFINE_DPS_METHODS(GatedDeltaNetGgmlCacheOp, getOutputsMutable)
DEFINE_DPS_METHODS(SsmConvGgmlCacheOp, getOutputsMutable)
DEFINE_DPS_METHODS(SetRowsOp, getOutputMutable)
DEFINE_DPS_METHODS(HeadNormRopeOp, getOutputMutable)
DEFINE_DPS_METHODS(GatedDeltaNetGgmlPackedOp, getOutputsMutable)
DEFINE_DPS_METHODS(MoeRouteOp, getOutputsMutable)
DEFINE_DPS_METHODS(TokenMajorGqaOp, getOutputMutable)
DEFINE_DPS_METHODS(SsmScanOp, getOutputsMutable)
DEFINE_DPS_METHODS(KQuantGetRowsOp, getOutputMutable)
DEFINE_DPS_METHODS(StridedGatherOp, getOutputMutable)
DEFINE_DPS_METHODS(LightningIndexerOp, getOutputMutable)
DEFINE_DPS_METHODS(SelectTopKOp, getOutputMutable)
DEFINE_DPS_METHODS(TopKMaskOp, getOutputMutable)

#undef DEFINE_DPS_METHODS

LogicalResult QuantizeQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");

  auto activationType = cast<ShapedType>(getActivation().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!activationType.getElementType().isF32() ||
      !outputType.getElementType().isUnsignedInteger(8))
    return emitOpError("requires an f32 activation and a ui8 output");
  if (activationType.getRank() < 2 ||
      outputType.getRank() != activationType.getRank())
    return emitOpError("requires a rank >= 2 activation and an equal-rank "
                       "output");

  const int64_t k = getK();
  if (k <= 0 || k % kquant::kQ8_1BlockElements != 0)
    return emitOpError("requires K to be a positive multiple of 32");
  if (activationType.getShape().back() != k)
    return emitOpError("requires the activation's innermost dimension to be K");
  if (failed(verifyQ8Activation(*this, outputType, k)) ||
      failed(verifyRowPrefix(*this, activationType, outputType)))
    return failure();
  if (!kquant::getQuantizeActivationId(getInputActivation()))
    return emitOpError(
        "requires input_activation \"none\", \"silu\" or \"relu_sqr\"");
  if (!kquant::getQuantizeGateId(getGateActivation()))
    return emitOpError("requires gate_activation \"none\" or \"sigmoid\"");
  if (!getInputScaleAttr().getValue().isFinite())
    return emitOpError("requires a finite input_scale");
  if (Value gate = getGate()) {
    auto gateType = cast<ShapedType>(gate.getType());
    if (!hasIdentityMemRefLayout(gate) || !gateType.getElementType().isF32() ||
        gateType.getRank() != activationType.getRank() ||
        failed(mlir::verifyCompatibleShape(gateType.getShape(),
                                           activationType.getShape())))
      return emitOpError(
          "requires an identity-layout f32 gate of the activation's shape");
  }
  return success();
}

LogicalResult QuantizeQ8_1RowScaledOp::verify() {
  if (getOutputs().size() != 2)
    return emitOpError(
        "requires two outputs: the Q8_1 rows and their divisors");
  if (failed(verifyDpsMode(*this)))
    return failure();
  for (Value output : getOutputs())
    if (!hasIdentityMemRefLayout(output))
      return emitOpError("requires identity-layout output memrefs");

  auto activationType = cast<ShapedType>(getActivation().getType());
  auto outputType = cast<ShapedType>(getOutputs()[0].getType());
  auto scalesType = cast<ShapedType>(getOutputs()[1].getType());
  if (!activationType.getElementType().isF32() ||
      !outputType.getElementType().isUnsignedInteger(8) ||
      !scalesType.getElementType().isF32())
    return emitOpError(
        "requires an f32 activation, a ui8 output and f32 divisors");
  const int64_t rank = activationType.getRank();
  if (rank < 2 || outputType.getRank() != rank || scalesType.getRank() != rank)
    return emitOpError("requires a rank >= 2 activation and equal-rank "
                       "outputs");
  const int64_t k = getK();
  if (k <= 0 || k % kquant::kQ8_1BlockElements != 0)
    return emitOpError("requires K to be a positive multiple of 32");
  if (activationType.getShape().back() != k)
    return emitOpError("requires the activation's innermost dimension to be K");
  if (failed(verifyQ8Activation(*this, outputType, k)) ||
      failed(verifyRowPrefix(*this, activationType, outputType)) ||
      failed(verifyRowPrefix(*this, activationType, scalesType)))
    return failure();
  if (scalesType.getShape().back() != 1)
    return emitOpError("requires one divisor a row");
  if (Value multipliers = getMultipliers()) {
    auto multipliersType = cast<ShapedType>(multipliers.getType());
    if (!multipliersType.getElementType().isF32() ||
        multipliersType.getRank() != rank ||
        failed(mlir::verifyCompatibleShape(multipliersType.getShape(),
                                           scalesType.getShape())))
      return emitOpError("requires f32 multipliers of the divisors' shape");
  }
  for (FloatAttr value :
       {getAmaxScaleAttr(), getLogScaleAttr(), getExponentMinAttr(),
        getExponentMaxAttr(), getExpScaleAttr()})
    if (!value.getValue().isFinite())
      return emitOpError("requires finite scales and exponent bounds");
  if (getExponentMin().convertToFloat() > getExponentMax().convertToFloat())
    return emitOpError("requires exponent_min <= exponent_max");
  return success();
}

LogicalResult RowProgramOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  const int64_t k = getK();
  if (k <= 0)
    return emitOpError("requires a positive K");
  if (getRows().size() > HIP_ROW_PROGRAM_MAX_ROWS ||
      getVectors().size() > HIP_ROW_PROGRAM_MAX_VECTORS ||
      getOutputs().empty() || getOutputs().size() > HIP_ROW_PROGRAM_MAX_OUTPUTS)
    return emitOpError("requires at most 4 rows, 8 vectors and 1 to 8 "
                       "outputs");
  if (getRegisters() < 1 || getRegisters() > 8)
    return emitOpError("requires 1 to 8 registers");
  ArrayRef<int32_t> code = getCode();
  if (code.empty() || code.size() % 4 != 0 ||
      code.size() / 4 > HIP_ROW_PROGRAM_MAX_INSTRUCTIONS)
    return emitOpError("requires 1 to 64 instructions of 4 values");
  for (Value row : getRows()) {
    auto type = cast<ShapedType>(row.getType());
    if (!(type.getElementType().isF32() || type.getElementType().isF16()) ||
        type.getRank() < 1 || type.getShape().back() != k)
      return emitOpError("requires F32 or F16 rows of K values");
  }
  for (Value vector : getVectors()) {
    auto type = cast<ShapedType>(vector.getType());
    if (!type.getElementType().isF32() || !type.hasStaticShape() ||
        (type.getNumElements() != k && type.getNumElements() != 1))
      return emitOpError("requires F32 vectors of K values or one");
  }
  // The store each output takes.
  SmallVector<int> stores;
  for (Value output : getOutputs()) {
    auto type = cast<ShapedType>(output.getType());
    if (!hasIdentityMemRefLayout(output) || type.getRank() < 1)
      return emitOpError("requires identity-layout outputs");
    if (type.getElementType().isF32() && type.getShape().back() == k)
      stores.push_back(HIP_ROW_STORE);
    else if (type.getElementType().isF16() && type.getShape().back() == k)
      stores.push_back(HIP_ROW_STORE_F16);
    else if (k % kquant::kQ8_1BlockElements == 0 &&
             type.getElementType().isUnsignedInteger(8) &&
             type.getShape().back() ==
                 k / kquant::kQ8_1BlockElements * kquant::kQ8_1BlockBytes)
      stores.push_back(HIP_ROW_STORE_Q8);
    else
      return emitOpError("requires F32 or F16 rows, or their Q8_1 blocks (K a "
                         "multiple of 32), as outputs");
  }
  const int64_t registers = getRegisters();
  for (size_t at = 0; at < code.size(); at += 4) {
    const int op = code[at], dst = code[at + 1], a = code[at + 2],
              b = code[at + 3];
    auto reg = [&](int r) { return r >= 0 && r < registers; };
    bool ok = false;
    switch (op) {
    case HIP_ROW_LOAD:
      ok = reg(dst) && a >= 0 && a < static_cast<int>(getRows().size());
      break;
    case HIP_ROW_RMS:
      ok = dst >= 0 && dst < HIP_ROW_PROGRAM_MAX_SCALARS && reg(a);
      break;
    case HIP_ROW_CENTER:
      ok = reg(dst) && reg(a);
      break;
    case HIP_ROW_GELU:
      ok = reg(dst) && reg(a) && (b == 0 || b == 1);
      break;
    case HIP_ROW_SCALE:
      ok = reg(dst) && reg(a) && b >= 0 && b < HIP_ROW_PROGRAM_MAX_SCALARS;
      break;
    case HIP_ROW_MUL_VECTOR:
    case HIP_ROW_MUL_SCALAR:
    case HIP_ROW_ADD_VECTOR:
      ok = reg(dst) && reg(a) && b >= 0 &&
           b < static_cast<int>(getVectors().size());
      break;
    case HIP_ROW_ADD:
    case HIP_ROW_MUL:
      ok = reg(dst) && reg(a) && reg(b);
      break;
    case HIP_ROW_STORE:
    case HIP_ROW_STORE_F16:
    case HIP_ROW_STORE_Q8:
      ok = dst >= 0 && dst < static_cast<int>(stores.size()) && reg(a) &&
           stores[dst] == op;
      break;
    default:
      break;
    }
    if (!ok)
      return emitOpError("has an invalid instruction at ") << at / 4;
  }
  return success();
}

LogicalResult RmsNormQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto inputType = cast<ShapedType>(getInput().getType());
  auto gammaType = cast<ShapedType>(getGamma().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!inputType.getElementType().isF32() ||
      !gammaType.getElementType().isF32())
    return emitOpError("requires f32 input and gamma");
  if (!outputType.getElementType().isUnsignedInteger(8) ||
      outputType.getRank() < 2)
    return emitOpError("requires a ui8 Q8_1 output of rank >= 2");
  if (Value gate = getGate())
    if (gate.getType() != getInput().getType())
      return emitOpError("requires a gate of the input's type");
  const int64_t k = getK();
  const int64_t width = getGroupWidth();
  if (k <= 0 || width <= 0 || width % kquant::kQ8_1BlockElements != 0 ||
      k % width != 0)
    return emitOpError("requires a group width of whole Q8_1 blocks that "
                       "divides K");
  if (!gammaType.hasStaticShape() ||
      (gammaType.getNumElements() != width && gammaType.getNumElements() != k))
    return emitOpError("requires a gamma of the group width or of K values");
  if (inputType.hasStaticShape() && outputType.hasStaticShape() &&
      inputType.getNumElements() !=
          outputType.getNumElements() / outputType.getShape().back() * k)
    return emitOpError("requires K input values a row of the output");
  const llvm::APFloat &epsilon = getEpsilonAttr().getValue();
  if (!epsilon.isFinite() || epsilon.isNegative())
    return emitOpError("requires epsilon to be finite and non-negative");
  return verifyQ8Activation(*this, outputType, k);
}

LogicalResult SkipRmsNormQ8_1Op::verify() {
  if (getOutputs().size() != 2 && getOutputs().size() != 3)
    return emitOpError("requires two or three outputs: the sum, its Q8_1 "
                       "form and optionally its normalized value");
  if (failed(verifyDpsMode(*this)))
    return failure();

  Value sum = getOutputs()[0];
  Value quantized = getOutputs()[1];
  auto inputType = cast<ShapedType>(getInput().getType());
  auto skipType = cast<ShapedType>(getSkip().getType());
  auto gammaType = cast<ShapedType>(getGamma().getType());
  auto sumType = cast<ShapedType>(sum.getType());
  auto quantizedType = cast<ShapedType>(quantized.getType());
  if (!inputType.getElementType().isF32() ||
      !skipType.getElementType().isF32() ||
      !gammaType.getElementType().isF32() || !sumType.getElementType().isF32())
    return emitOpError("requires f32 input, skip, gamma and sum");
  if (!quantizedType.getElementType().isUnsignedInteger(8))
    return emitOpError("requires a ui8 Q8_1 output");
  if (inputType.getRank() != 4 || quantizedType.getRank() != 4)
    return emitOpError("requires rank-4 input and outputs");
  if (skipType.getShape() != inputType.getShape() ||
      sumType.getShape() != inputType.getShape())
    return emitOpError("requires identical input, skip and sum shapes");

  const int64_t k = getK();
  if (k <= 0 || k % kquant::kQ8_1BlockElements != 0)
    return emitOpError("requires K to be a positive multiple of 32");
  if (inputType.getShape().back() != k)
    return emitOpError("requires the input's innermost dimension to be K");
  if (gammaType.getRank() != 1 || gammaType.getDimSize(0) != k)
    return emitOpError("requires a rank-1 gamma of K values");
  if (Value skipGamma = getSkipGamma()) {
    auto skipGammaType = cast<ShapedType>(skipGamma.getType());
    if (skipGammaType != gammaType)
      return emitOpError("requires a skip gamma shaped as gamma");
  }
  const llvm::APFloat &epsilon = getEpsilonAttr().getValue();
  if (!epsilon.isFinite() || epsilon.isNegative())
    return emitOpError("requires epsilon to be finite and non-negative");
  if (!hasIdentityMemRefLayout(sum) || !hasIdentityMemRefLayout(quantized))
    return emitOpError("requires identity-layout output memrefs");
  if (getOutputs().size() == 3) {
    Value normalized = getOutputs()[2];
    auto normalizedType = cast<ShapedType>(normalized.getType());
    if (!normalizedType.getElementType().isF32() ||
        normalizedType.getShape() != inputType.getShape() ||
        !hasIdentityMemRefLayout(normalized))
      return emitOpError("requires an f32 identity-layout normalized output "
                         "of the input's shape");
  }
  if (failed(verifyQ8Activation(*this, quantizedType, k)) ||
      failed(verifyRowPrefix(*this, inputType, quantizedType)))
    return failure();
  return success();
}

LogicalResult KQuantMatmulOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");

  auto activationType = cast<ShapedType>(getActivation().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!activationType.getElementType().isF32() ||
      !outputType.getElementType().isF32())
    return emitOpError("requires an f32 activation and output");
  if (activationType.getRank() < 2 ||
      outputType.getRank() != activationType.getRank())
    return emitOpError("requires a rank >= 2 activation and an equal-rank "
                       "output");
  const int64_t k = getK();
  const int64_t n = getN();
  if (n <= 0)
    return emitOpError("requires N to be positive");
  if (activationType.getShape().back() != k)
    return emitOpError("requires the activation's innermost dimension to be K");
  if (outputType.getShape().back() != n)
    return emitOpError("requires the output's innermost dimension to be N");
  if (failed(verifyPackedWeights(*this,
                                 cast<ShapedType>(getPackedWeights().getType()),
                                 n, k, getFormat(), "packed_weights")) ||
      failed(verifyRowPrefix(*this, activationType, outputType)))
    return failure();
  return success();
}

/// A product's optional Q8_1 copy of its output (`quantized_output`): the
/// output's rows of N values, N a multiple of 32, in Q8_1; and the
/// activation applied first, which only a quantized output takes.
static LogicalResult verifyQuantizedOutput(Operation *op, Value output,
                                           Value quantized, int64_t n,
                                           StringRef activation) {
  if (activation != "none" && (activation != "relu_sqr" || !quantized))
    return op->emitOpError("requires output_activation \"none\", or "
                           "\"relu_sqr\" with a quantized output");
  if (!quantized)
    return success();
  auto outputType = cast<ShapedType>(output.getType());
  auto quantizedType = cast<ShapedType>(quantized.getType());
  if (!quantizedType.getElementType().isUnsignedInteger(8) ||
      quantizedType.getRank() != outputType.getRank() ||
      n % kquant::kQ8_1BlockElements != 0 ||
      quantizedType.getShape().back() !=
          n / kquant::kQ8_1BlockElements * kquant::kQ8_1BlockBytes ||
      !hasIdentityMemRefLayout(quantized))
    return op->emitOpError("requires a ui8 identity-layout quantized output of "
                           "the output's rows in Q8_1, N a multiple of 32");
  for (int64_t dimension : llvm::seq<int64_t>(outputType.getRank() - 1))
    if (!areCompatibleDimensions(outputType.getDimSize(dimension),
                                 quantizedType.getDimSize(dimension)))
      return op->emitOpError("requires the quantized output's rows to be the "
                             "output's");
  return success();
}

LogicalResult KQuantMatmulQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyQuantizedOutput(*this, getOutput(), getQuantizedOutput(),
                                   getN(), getOutputActivation())))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");

  auto activationType = cast<ShapedType>(getQuantizedActivation().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!activationType.getElementType().isUnsignedInteger(8) ||
      !outputType.getElementType().isF32())
    return emitOpError("requires a ui8 Q8_1 activation and an f32 output");
  if (activationType.getRank() < 2 ||
      outputType.getRank() != activationType.getRank())
    return emitOpError("requires a rank >= 2 activation and an equal-rank "
                       "output");
  const int64_t k = getK();
  const int64_t n = getN();
  if (n <= 0)
    return emitOpError("requires N to be positive");
  if (outputType.getShape().back() != n)
    return emitOpError("requires the output's innermost dimension to be N");
  if (failed(verifyPackedWeights(
          *this, cast<ShapedType>(getPackedWeights().getType()), n, k,
          getFormat(), "packed_weights", getRowOffset())) ||
      failed(verifyQ8Activation(*this, activationType, k)) ||
      failed(verifyRowPrefix(*this, activationType, outputType)))
    return failure();
  return success();
}

LogicalResult KQuantMatmulQ8_1PartsOp::verify() {
  const size_t parts = getOutputs().size();
  if (parts < 2 || parts > HIP_KQUANT_MAX_PARTS ||
      getPackedWeights().size() != parts || getNs().size() != parts ||
      getRowOffsets().size() != parts)
    return emitOpError("requires two to four parts, each a weight, an "
                       "output, N and a row offset");
  if (failed(verifyDpsMode(*this)))
    return failure();
  auto activationType = cast<ShapedType>(getQuantizedActivation().getType());
  if (!activationType.getElementType().isUnsignedInteger(8) ||
      activationType.getRank() < 2)
    return emitOpError("requires a ui8 Q8_1 activation of rank >= 2");
  if (failed(verifyQ8Activation(*this, activationType, getK())))
    return failure();
  for (size_t p : llvm::seq(parts)) {
    Value output = getOutputs()[p];
    auto outputType = cast<ShapedType>(output.getType());
    const int64_t n = getNs()[p];
    if (!hasIdentityMemRefLayout(output) ||
        !outputType.getElementType().isF32() ||
        outputType.getRank() != activationType.getRank() || n <= 0 ||
        outputType.getShape().back() != n)
      return emitOpError("requires identity-layout f32 outputs of the "
                         "activation's rank, N values a row");
    if (failed(verifyPackedWeights(
            *this, cast<ShapedType>(getPackedWeights()[p].getType()), n, getK(),
            getFormat(), "packed_weights", getRowOffsets()[p])) ||
        failed(verifyRowPrefix(*this, activationType, outputType)))
      return failure();
  }
  return success();
}

LogicalResult KQuantSwigluQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyQuantizedOutput(*this, getOutput(), getQuantizedOutput(),
                                   getN(), "none")))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");

  auto activationType = cast<ShapedType>(getQuantizedActivation().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!activationType.getElementType().isUnsignedInteger(8) ||
      !outputType.getElementType().isF32())
    return emitOpError("requires a ui8 Q8_1 activation and an f32 output");
  if (activationType.getRank() != 4 || outputType.getRank() != 4)
    return emitOpError("requires a rank-4 activation and output");
  if (failed(verifySwiGluFormatPair(*this, getGateFormat(), getUpFormat())))
    return failure();
  if (!kquant::getGluActivationId(getActivation()))
    return emitOpError("requires activation \"silu\" or \"gelu_tanh\", got \"")
           << getActivation() << "\"";
  const int64_t k = getK();
  const int64_t n = getN();
  if (n <= 0)
    return emitOpError("requires N to be positive");
  if (outputType.getShape().back() != n)
    return emitOpError("requires the output's innermost dimension to be N");
  if (failed(verifyPackedWeights(
          *this, cast<ShapedType>(getGateWeights().getType()), n, k,
          getGateFormat(), "gate_weights", getGateRowOffset())) ||
      failed(verifyPackedWeights(
          *this, cast<ShapedType>(getUpWeights().getType()), n, k,
          getUpFormat(), "up_weights", getUpRowOffset())) ||
      failed(verifyQ8Activation(*this, activationType, k)) ||
      failed(verifyRowPrefix(*this, activationType, outputType)))
    return failure();
  return success();
}

LogicalResult LightningIndexerOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto qType = cast<ShapedType>(getQ().getType());
  auto kType = cast<ShapedType>(getK().getType());
  auto weightsType = cast<ShapedType>(getWeights().getType());
  auto maskType = cast<ShapedType>(getMask().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  for (ShapedType type : {qType, kType, weightsType, maskType, outputType})
    if (type.getRank() != 4 || type.getDimSize(0) != 1)
      return emitOpError("requires rank-4 operands of one stream");
  const auto f16OrF32 = [](Type type) { return type.isF16() || type.isF32(); };
  if (!qType.getElementType().isF32() ||
      !weightsType.getElementType().isF32() ||
      !outputType.getElementType().isF32() ||
      !f16OrF32(kType.getElementType()) || !f16OrF32(maskType.getElementType()))
    return emitOpError("requires f32 q, weights and output, and f16 or f32 k "
                       "and mask");
  const int64_t heads = qType.getDimSize(2);
  const int64_t width = qType.getDimSize(3);
  if (ShapedType::isDynamic(heads) || ShapedType::isDynamic(width) ||
      kType.getDimSize(2) != 1 || kType.getDimSize(3) != width ||
      weightsType.getDimSize(1) != 1 || weightsType.getDimSize(3) != heads ||
      outputType.getDimSize(1) != 1 || maskType.getDimSize(1) != 1)
    return emitOpError("requires q [1, T, H, D], k [1, N, 1, D], weights "
                       "[1, 1, T, H] of static H and D, a mask and an output "
                       "[1, 1, rows, N]");
  if (failed(mlir::verifyCompatibleShape(
          ArrayRef<int64_t>{qType.getDimSize(1), kType.getDimSize(1)},
          ArrayRef<int64_t>{outputType.getDimSize(2),
                            outputType.getDimSize(3)})) ||
      failed(mlir::verifyCompatibleShape(weightsType.getDimSize(2),
                                         qType.getDimSize(1))) ||
      failed(mlir::verifyCompatibleShape(maskType.getDimSize(3),
                                         kType.getDimSize(1))))
    return emitOpError("requires the output [1, 1, T, N] of q's tokens and "
                       "k's keys, and a mask of the keys");
  return success();
}

LogicalResult SelectTopKOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto inputType = cast<ShapedType>(getInput().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!inputType.getElementType().isF32() ||
      !outputType.getElementType().isInteger(32) || inputType.getRank() < 1 ||
      inputType.getRank() != outputType.getRank() ||
      failed(mlir::verifyCompatibleShape(inputType.getShape().drop_back(),
                                         outputType.getShape().drop_back())))
    return emitOpError("requires f32 rows and i32 index rows alike but for "
                       "their last extent");
  const int64_t n = inputType.getShape().back();
  const int64_t k = outputType.getShape().back();
  if (!ShapedType::isDynamic(n) && !ShapedType::isDynamic(k) && k > n)
    return emitOpError("requires k at most the row's length");
  return success();
}

LogicalResult TopKMaskOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto maskType = cast<ShapedType>(getMask().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  auto topKType = cast<ShapedType>(getTopK().getType());
  if (maskType.getRank() != 2 || outputType.getRank() != 2 ||
      topKType.getRank() != 2 ||
      maskType.getElementType() != outputType.getElementType() ||
      (!outputType.getElementType().isF16() &&
       !outputType.getElementType().isF32()) ||
      !topKType.getElementType().isInteger(32))
    return emitOpError("requires an f16 or f32 [1|R, N] mask and output and "
                       "i32 [R, P] picks");
  const auto rank2 = [](Value value, bool isFloat) {
    if (!value)
      return true;
    auto type = cast<ShapedType>(value.getType());
    return type.getRank() == 2 &&
           (isFloat ? type.getElementType().isF32()
                    : type.getElementType().isInteger(32));
  };
  if (!rank2(getScore(), true) || !rank2(getBlocks(), false) ||
      !rank2(getExtra(), false))
    return emitOpError("requires f32 [R, Q] scores and i32 [Q, L] blocks and "
                       "[R, E] extra cells");
  return success();
}

LogicalResult TokenMajorGqaOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");

  auto queryType = cast<ShapedType>(getQuery().getType());
  auto keyType = cast<ShapedType>(getKeyCache().getType());
  auto valueType = cast<ShapedType>(getValueCache().getType());
  auto maskType = cast<ShapedType>(getMask().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!queryType.getElementType().isF32() ||
      !outputType.getElementType().isF32())
    return emitOpError("requires an f32 query and output");
  if (!keyType.getElementType().isF16() ||
      !valueType.getElementType().isF16() || !maskType.getElementType().isF16())
    return emitOpError("requires f16 key_cache, value_cache and mask");
  if (queryType.getRank() != 4 || keyType.getRank() != 4 ||
      valueType.getRank() != 4 || maskType.getRank() != 4 ||
      outputType.getRank() != 4)
    return emitOpError("requires rank-4 query, caches, mask and output");

  ArrayRef<int64_t> queryShape = queryType.getShape();
  ArrayRef<int64_t> keyShape = keyType.getShape();
  ArrayRef<int64_t> maskShape = maskType.getShape();
  for (auto [shape, name] :
       {std::pair{queryShape, "query"}, std::pair{keyShape, "key_cache"}}) {
    for (int64_t dimension : {0, 2, 3}) {
      if (ShapedType::isDynamic(shape[dimension]) || shape[dimension] <= 0) {
        return emitOpError() << "requires static positive " << name
                             << " dimensions 0, 2 and 3";
      }
    }
  }
  const int64_t batch = queryShape[0];
  const int64_t sequence = queryShape[1];
  const int64_t cacheCapacity = keyShape[1];
  ArrayRef<int64_t> valueShape = valueType.getShape();
  if (valueShape.drop_back() != keyShape.drop_back())
    return emitOpError("requires the key_cache's B, C and G in value_cache");
  if (keyShape[0] != batch || keyShape[3] != queryShape[3])
    return emitOpError("requires the caches' B and D to be the query's");
  ArrayRef<int64_t> outputShape = outputType.getShape();
  if (outputShape.drop_back() != queryShape.drop_back())
    return emitOpError("requires the output's B, S and H to be the query's");
  const int64_t valueDimension = outputShape[3];
  if (ShapedType::isDynamic(valueShape[3]) ||
      ShapedType::isDynamic(valueDimension) || valueShape[3] < valueDimension)
    return emitOpError("requires the output's D to be at most value_cache's");
  if (!isTokenMajorGqaDimensions(queryShape[3], valueDimension)) {
    InFlightDiagnostic diagnostic = emitOpError(
        "requires D and the output's D to be a pair the kernel has, one of");
#define HIP_TOKEN_MAJOR_GQA_WIDTHS_PRINT(KEY, VALUE, GROUP)                    \
  diagnostic << " " #KEY "/" #VALUE;
    HIP_TOKEN_MAJOR_GQA_WIDTHS(HIP_TOKEN_MAJOR_GQA_WIDTHS_PRINT)
#undef HIP_TOKEN_MAJOR_GQA_WIDTHS_PRINT
    return diagnostic;
  }
  if (!ShapedType::isDynamic(cacheCapacity) &&
      !isTokenMajorGqaCapacity(queryShape[3], cacheCapacity))
    return emitOpError("requires a cache of whole ")
           << HIP_TOKEN_MAJOR_GQA_KEY_TILE << "-row tiles for " << queryShape[3]
           << "-wide keys";
  if (queryShape[2] % keyShape[2] != 0)
    return emitOpError("requires query H to be a multiple of the caches' G");
  if (ShapedType::isDynamic(maskShape[0]) ||
      (maskShape[0] != 1 && maskShape[0] != batch) || maskShape[1] != 1 ||
      maskShape[2] != sequence || maskShape[3] != cacheCapacity)
    return emitOpError("requires a [1|B, 1, S, C] mask");

  if (Value sinks = getSinks()) {
    auto sinksType = cast<ShapedType>(sinks.getType());
    if (!sinksType.getElementType().isF32() || !sinksType.hasStaticShape() ||
        sinksType.getNumElements() != queryShape[2])
      return emitOpError("requires f32 sinks, one per query head");
  }
  if (Value writtenRows = getWrittenRows()) {
    auto rowsType = cast<ShapedType>(writtenRows.getType());
    if (!rowsType.getElementType().isSignlessInteger(64) ||
        rowsType.getRank() != 4 || rowsType.getDimSize(0) != 1 ||
        rowsType.getDimSize(1) != 1 || rowsType.getDimSize(2) != 1 ||
        !areCompatibleDimensions(rowsType.getDimSize(3), sequence))
      return emitOpError("requires i64 written_rows [1, 1, 1, S]");
  }
  const llvm::APFloat &scale = getScaleAttr().getValue();
  if (!scale.isFinite() || !(scale.convertToDouble() > 0.0))
    return emitOpError("requires a finite positive scale");
  return success();
}

/// An optional bias of the routed products: F32 with a row of N per expert.
LogicalResult verifyExpertBias(Operation *operation, Value bias, int64_t rows,
                               StringRef name) {
  if (!bias)
    return success();
  auto type = cast<ShapedType>(bias.getType());
  if (!type.getElementType().isF32() || !type.hasStaticShape() ||
      type.getNumElements() != rows)
    return operation->emitOpError()
           << "requires an f32 " << name << " of expert_count * N elements";
  return success();
}

LogicalResult KQuantMulMatIdQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyQuantizedOutput(*this, getOutput(), getQuantizedOutput(),
                                   getN(), getOutputActivation())))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  int64_t rows = 0;
  if (llvm::MulOverflow(static_cast<int64_t>(getExpertCount()),
                        static_cast<int64_t>(getN()), rows))
    return emitOpError("expert matrix rows overflow int64");
  if (failed(verifyRoutedOperands(*this, getQuantizedActivation(),
                                  getExpertIds(), getOutput(), getK(), getN(),
                                  getExpertCount(), /*weightedSum=*/false)) ||
      failed(verifyPackedWeights(
          *this, cast<ShapedType>(getPackedWeights().getType()), rows, getK(),
          getFormat(), "packed_weights")) ||
      failed(verifyExpertBias(*this, getBias(), rows, "bias")))
    return failure();
  return success();
}

LogicalResult KQuantMulMatIdSwigluQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyQuantizedOutput(*this, getOutput(), getQuantizedOutput(),
                                   getN(), "none")))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  if (failed(verifySwiGluFormatPair(*this, getGateFormat(), getUpFormat())))
    return failure();
  if (getActivation() != "silu" && getActivation() != "gelu_tanh")
    return emitOpError("requires activation \"silu\" or \"gelu_tanh\"");
  const int64_t expertRows = getExpertRows() ? getExpertRows() : getN();
  if (getExpertRows() &&
      (getGateBias() || getUpBias() || getGateRowOffset() < 0 ||
       getUpRowOffset() < 0 ||
       getGateRowOffset() + static_cast<int64_t>(getN()) > expertRows ||
       getUpRowOffset() + static_cast<int64_t>(getN()) > expertRows))
    return emitOpError("requires a fused gate-up weight's rows within an "
                       "expert's, and no biases");
  int64_t rows = 0;
  int64_t biasRows = 0;
  if (llvm::MulOverflow(static_cast<int64_t>(getExpertCount()), expertRows,
                        rows) ||
      llvm::MulOverflow(static_cast<int64_t>(getExpertCount()),
                        static_cast<int64_t>(getN()), biasRows))
    return emitOpError("expert matrix rows overflow int64");
  if (failed(verifyRoutedOperands(*this, getQuantizedActivation(),
                                  getExpertIds(), getOutput(), getK(), getN(),
                                  getExpertCount(), /*weightedSum=*/false)) ||
      failed(verifyPackedWeights(
          *this, cast<ShapedType>(getGateWeights().getType()), rows, getK(),
          getGateFormat(), "gate_weights")) ||
      failed(verifyPackedWeights(*this,
                                 cast<ShapedType>(getUpWeights().getType()),
                                 rows, getK(), getUpFormat(), "up_weights")) ||
      failed(verifyExpertBias(*this, getGateBias(), biasRows, "gate_bias")) ||
      failed(verifyExpertBias(*this, getUpBias(), biasRows, "up_bias")))
    return failure();
  const float alpha = getActivationAlpha().convertToFloat();
  const float beta = getActivationBeta().convertToFloat();
  const float limit = getSwigluLimit().convertToFloat();
  if (!std::isfinite(alpha) || !std::isfinite(beta) || !std::isfinite(limit) ||
      limit < 0.0f)
    return emitOpError("requires finite activation_alpha and activation_beta "
                       "and a finite non-negative swiglu_limit");
  return success();
}

LogicalResult KQuantMulMatIdWeightedSumQ8_1Op::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto weightsType = cast<ShapedType>(getRouteWeights().getType());
  auto idsType = cast<ShapedType>(getExpertIds().getType());
  if (!weightsType.getElementType().isF32() ||
      weightsType.getShape() != idsType.getShape())
    return emitOpError("requires f32 route weights shaped as the expert ids");
  int64_t rows = 0;
  if (llvm::MulOverflow(static_cast<int64_t>(getExpertCount()),
                        static_cast<int64_t>(getN()), rows))
    return emitOpError("expert matrix rows overflow int64");
  if (failed(verifyRoutedOperands(*this, getQuantizedActivation(),
                                  getExpertIds(), getOutput(), getK(), getN(),
                                  getExpertCount(), /*weightedSum=*/true)) ||
      failed(verifyPackedWeights(
          *this, cast<ShapedType>(getPackedWeights().getType()), rows, getK(),
          getFormat(), "packed_weights")) ||
      failed(verifyExpertBias(*this, getBias(), rows, "bias")))
    return failure();
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (Value shared = getSharedActivation()) {
    auto sharedType = cast<ShapedType>(shared.getType());
    if (!getSharedWeights() || getAddend() || sharedType.getRank() != 4 ||
        outputType.getRank() != 4 ||
        failed(
            mlir::verifyCompatibleShape(sharedType.getShape().drop_back(),
                                        outputType.getShape().drop_back())) ||
        failed(verifyQ8Activation(*this, sharedType, getSharedK())) ||
        failed(verifyPackedWeights(
            *this, cast<ShapedType>(getSharedWeights().getType()), getN(),
            getSharedK(), getSharedFormat(), "shared_weights")))
      return emitOpError("requires a shared expert's Q8_1 activation of the "
                         "output's rows and its weights [N, shared_k], and no "
                         "addend");
  } else if (getSharedWeights()) {
    return emitOpError("requires a shared expert's activation for its "
                       "weights");
  }
  if (getAddendGate() && !getAddend() && !getSharedActivation())
    return emitOpError("requires an addend for an addend_gate");
  if (Value scale = getExpertScale()) {
    auto scaleType = cast<ShapedType>(scale.getType());
    if (!scaleType.getElementType().isF32() || !scaleType.hasStaticShape() ||
        scaleType.getNumElements() != static_cast<int64_t>(getExpertCount()))
      return emitOpError("requires an F32 expert_scale of one value an "
                         "expert");
  }
  if (Value addend = getAddend()) {
    auto addendType = cast<ShapedType>(addend.getType());
    if (!addendType.getElementType().isF32() ||
        failed(mlir::verifyCompatibleShape(addendType, outputType)))
      return emitOpError("requires an f32 addend shaped as the output");
  }
  if (Value gate = getAddendGate()) {
    auto gateType = cast<ShapedType>(gate.getType());
    if (!gateType.getElementType().isF32() || gateType.getRank() != 4 ||
        outputType.getRank() != 4 || gateType.getDimSize(3) != 1 ||
        failed(mlir::verifyCompatibleShape(gateType.getShape().drop_back(),
                                           outputType.getShape().drop_back())))
      return emitOpError("requires an f32 addend_gate of one value a token");
  }
  return success();
}

/// The operands of GGML's gated delta rule, either form: the inputs as
/// documented on hip.gated_delta_net_ggml, `output` [1, 1, rows, Hv * D].
static LogicalResult verifyGatedDeltaNetGgml(Operation *op, Value query,
                                             Value key, Value value, Value gate,
                                             Value beta, Value state,
                                             Value output) {
  if (!hasIdentityMemRefLayout(output))
    return op->emitOpError("requires an identity-layout output memref");
  const std::array<ShapedType, 7> types = {
      cast<ShapedType>(query.getType()), cast<ShapedType>(key.getType()),
      cast<ShapedType>(value.getType()), cast<ShapedType>(gate.getType()),
      cast<ShapedType>(beta.getType()),  cast<ShapedType>(state.getType()),
      cast<ShapedType>(output.getType())};
  for (ShapedType type : types)
    if (type.getRank() != 4 || !type.getElementType().isF32())
      return op->emitOpError("requires rank-4 f32 operands and output");
  const auto &[queryType, keyType, valueType, gateType, betaType, stateType,
               outputType] = types;
  const int64_t width = valueType.getDimSize(3);
  const int64_t valueHeads = valueType.getDimSize(2);
  const int64_t keyHeads = queryType.getDimSize(2);
  if (width != 32 && width != 64 && width != 128 && width != 256)
    return op->emitOpError(
        "requires a static head width of 32, 64, 128 or 256");
  if (ShapedType::isDynamic(valueHeads) || ShapedType::isDynamic(keyHeads) ||
      keyHeads <= 0 || valueHeads % keyHeads != 0)
    return op->emitOpError(
        "requires static value heads, a multiple of the query's");
  for (int64_t dimension : llvm::seq<int64_t>(4))
    if (!areCompatibleDimensions(queryType.getDimSize(dimension),
                                 keyType.getDimSize(dimension)))
      return op->emitOpError("requires the query's and key's shapes alike");
  for (ShapedType type : {queryType, gateType, betaType})
    if (!areCompatibleDimensions(type.getDimSize(0), valueType.getDimSize(0)) ||
        !areCompatibleDimensions(type.getDimSize(1), valueType.getDimSize(1)))
      return op->emitOpError(
          "requires the sequences and tokens of every operand alike");
  if (queryType.getDimSize(3) != width)
    return op->emitOpError("requires the query's and value's widths alike");
  for (ShapedType type : {gateType, betaType})
    if (type.getDimSize(2) != valueHeads || type.getDimSize(3) != 1)
      return op->emitOpError("requires one gate and beta per value head");
  if (!areCompatibleDimensions(stateType.getDimSize(0),
                               valueType.getDimSize(0)) ||
      stateType.getDimSize(1) != valueHeads ||
      stateType.getDimSize(2) != width || stateType.getDimSize(3) != width)
    return op->emitOpError("requires a state [B, Hv, D, D]");
  if (outputType.getDimSize(0) != 1 || outputType.getDimSize(1) != 1 ||
      outputType.getDimSize(3) != valueHeads * width)
    return op->emitOpError("requires an output [1, 1, rows, Hv * D]");
  return success();
}

/// The output rows the attention fills, B * T, when both are static.
static std::optional<int64_t> getGatedDeltaNetGgmlAttentionRows(Value value) {
  auto valueType = cast<ShapedType>(value.getType());
  if (valueType.isDynamicDim(0) || valueType.isDynamicDim(1))
    return std::nullopt;
  return valueType.getDimSize(0) * valueType.getDimSize(1);
}

void PrefetchOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSourceMutable(),
                       SideEffects::DefaultResource::get());
  // The side stream's work: not to be dropped or moved as a pure read.
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

/// A gated delta rule's replay of pending tokens: none, or keys
/// [B, P, Hk, D], values [B, P, Hv, D] and gates [B, 2 P, Hv, 1] (F32) and
/// counts [1, 1, 1, B] (I32) against the state [B, Hv, D, D], of one
/// snapshot; kept only when given.
/// A replay of `sequences` sequences' pending tokens, against a state of
/// `valueHeads` heads of width `width`.
static LogicalResult verifyGatedDeltaNetReplay(Operation *op, int64_t sequences,
                                               int64_t valueHeads,
                                               int64_t width, ValueRange replay,
                                               int64_t snapshots, bool keep) {
  if (replay.empty())
    return keep ? op->emitOpError("keeps a replay it was not given")
                : success();
  if (replay.size() != 4)
    return op->emitOpError("requires a replay of keys, values, gates and "
                           "counts");
  if (snapshots != 1)
    return op->emitOpError("requires one snapshot with a replay");
  auto keysType = cast<ShapedType>(replay[0].getType());
  auto valuesType = cast<ShapedType>(replay[1].getType());
  auto gatesType = cast<ShapedType>(replay[2].getType());
  auto countsType = cast<ShapedType>(replay[3].getType());
  for (ShapedType type : {keysType, valuesType, gatesType})
    if (type.getRank() != 4 || !type.getElementType().isF32())
      return op->emitOpError("requires rank-4 f32 pending rows");
  if (countsType.getRank() != 4 || !countsType.getElementType().isInteger(32))
    return op->emitOpError("requires rank-4 i32 counts");
  const int64_t pending = valuesType.getDimSize(1);
  if (ShapedType::isDynamic(pending) || pending <= 0 ||
      keysType.getDimSize(1) != pending || keysType.getDimSize(3) != width ||
      valuesType.getDimSize(2) != valueHeads ||
      valuesType.getDimSize(3) != width ||
      gatesType.getDimSize(1) != 2 * pending ||
      gatesType.getDimSize(2) != valueHeads || gatesType.getDimSize(3) != 1)
    return op->emitOpError("requires pending keys [B, P, Hk, D], values "
                           "[B, P, Hv, D] and gates [B, 2 P, Hv, 1]");
  for (ShapedType type : {keysType, valuesType, gatesType})
    if (!areCompatibleDimensions(type.getDimSize(0), sequences))
      return op->emitOpError("requires the pending rows of the state's "
                             "sequences");
  if (!areCompatibleDimensions(countsType.getDimSize(3), sequences) ||
      countsType.getDimSize(0) != 1 || countsType.getDimSize(1) != 1 ||
      countsType.getDimSize(2) != 1)
    return op->emitOpError("requires counts [1, 1, 1, B]");
  return success();
}

LogicalResult GatedDeltaNetGgmlOp::verify() {
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyGatedDeltaNetGgml(*this, getQuery(), getKey(), getValue(),
                                     getGate(), getBeta(), getState(),
                                     getOutput())))
    return failure();
  if (getSnapshots() <= 0)
    return emitOpError("requires at least one snapshot");
  auto stateType = cast<ShapedType>(getState().getType());
  if (failed(verifyGatedDeltaNetReplay(*this, stateType.getDimSize(0),
                                       stateType.getDimSize(1),
                                       stateType.getDimSize(3), getReplay(),
                                       getSnapshots(), getKeepReplayed())))
    return failure();
  // The kernel writes the snapshots after the attention without knowing the
  // buffer's size.
  auto valueType = cast<ShapedType>(getValue().getType());
  const int64_t rows = cast<ShapedType>(getOutput().getType()).getDimSize(2);
  const std::optional<int64_t> attentionRows =
      getGatedDeltaNetGgmlAttentionRows(getValue());
  if (attentionRows && !ShapedType::isDynamic(rows)) {
    const int64_t expected = *attentionRows + getSnapshots() *
                                                  valueType.getDimSize(0) *
                                                  valueType.getDimSize(3);
    if (rows != expected)
      return emitOpError() << "requires B * T + snapshots * B * D = "
                           << expected << " output rows, got " << rows;
  }
  return success();
}

LogicalResult GatedDeltaNetGgmlCacheOp::verify() {
  if (getOutputs().size() != 2)
    return emitOpError("requires two outputs: the attention and the cache");
  if (failed(verifyDpsMode(*this)) ||
      failed(verifyGatedDeltaNetGgml(*this, getQuery(), getKey(), getValue(),
                                     getGate(), getBeta(), getState(),
                                     getOutputs()[0])))
    return failure();
  const int64_t rows =
      cast<ShapedType>(getOutputs()[0].getType()).getDimSize(2);
  const std::optional<int64_t> attentionRows =
      getGatedDeltaNetGgmlAttentionRows(getValue());
  if (attentionRows && !ShapedType::isDynamic(rows) && rows < *attentionRows)
    return emitOpError() << "requires at least B * T = " << *attentionRows
                         << " rows in outputs[0], got " << rows;
  Value cache = getOutputs()[1];
  auto cacheType = cast<ShapedType>(cache.getType());
  if (!hasIdentityMemRefLayout(cache) || !cacheType.getElementType().isF32() ||
      !cacheType.hasStaticShape())
    return emitOpError("requires a static identity-layout f32 cache");
  if (getCache() && getCache().getType() != cache.getType())
    return emitOpError("requires the cache it copies of the cache's type");
  if (getSnapshots() <= 0 || getFirstElement() < 0 || getSlotStride() < 0)
    return emitOpError("requires a slot and non-negative offsets");
  auto stateType = cast<ShapedType>(getState().getType());
  if (failed(verifyGatedDeltaNetReplay(*this, stateType.getDimSize(0),
                                       stateType.getDimSize(1),
                                       stateType.getDimSize(3), getReplay(),
                                       getSnapshots(), getKeepReplayed())))
    return failure();
  // Every slot lies in the cache, and no two overlap, when the sequences are
  // known.
  auto valueType = cast<ShapedType>(getValue().getType());
  const int64_t sequences = valueType.getDimSize(0);
  if (!ShapedType::isDynamic(sequences)) {
    const int64_t width = valueType.getDimSize(3);
    const int64_t state = sequences * valueType.getDimSize(2) * width * width;
    if (getSnapshots() > 1 && getSlotStride() < state)
      return emitOpError() << "requires slot_stride >= B * Hv * D * D = "
                           << state << " with several snapshots, got "
                           << getSlotStride();
    if (getFirstElement() + (getSnapshots() - 1) * getSlotStride() + state >
        cacheType.getNumElements())
      return emitOpError("requires every slot in the cache");
  }
  return success();
}
LogicalResult SsmConvGgmlCacheOp::verify() {
  if (getOutputs().size() != 2)
    return emitOpError("requires two outputs: the convolution and the state");
  if (failed(verifyDpsMode(*this)))
    return failure();
  for (Value output : getOutputs())
    if (!hasIdentityMemRefLayout(output))
      return emitOpError("requires identity-layout output memrefs");
  auto xType = cast<ShapedType>(getX().getType());
  auto weightsType = cast<ShapedType>(getWeights().getType());
  auto stateType = cast<ShapedType>(getState().getType());
  auto outType = cast<ShapedType>(getOutputs()[0].getType());
  auto newStateType = cast<ShapedType>(getOutputs()[1].getType());
  for (ShapedType type : {xType, weightsType, stateType, outType, newStateType})
    if (!type.getElementType().isF32())
      return emitOpError("requires f32 operands");
  const int64_t k = getKernelSize();
  if (xType.getRank() != 4 || xType.getDimSize(0) != 1 ||
      xType.getDimSize(1) != 1 || xType.isDynamicDim(3) ||
      failed(mlir::verifyCompatibleShape(outType.getShape(), xType.getShape())))
    return emitOpError("requires x and the output [1, 1, T, C] of static C");
  const int64_t channels = xType.getDimSize(3);
  if (k < 2 || !weightsType.hasStaticShape() ||
      weightsType.getNumElements() != channels * k)
    return emitOpError("requires K >= 2 taps for each channel");
  if (Value window = getWindow()) {
    auto windowType = cast<ShapedType>(window.getType());
    if (!windowType.getElementType().isInteger(32) ||
        !windowType.hasStaticShape() || windowType.getNumElements() != k - 1)
      return emitOpError("requires a window of K - 1 I32 rows");
    if (!stateType.hasStaticShape() || stateType != newStateType ||
        stateType.getNumElements() % channels != 0 ||
        stateType.getNumElements() / channels < k - 1)
      return emitOpError("requires a cache of rows of C values, at least "
                         "K - 1, written back as the same type");
  } else if (!stateType.hasStaticShape() || stateType != newStateType ||
             stateType.getNumElements() != channels * (k - 1)) {
    return emitOpError("requires a state of K - 1 columns a channel, "
                       "written back as the same type");
  }
  if (getActivation() != "none" && getActivation() != "silu")
    return emitOpError("requires activation \"none\" or \"silu\"");
  if (Value bias = getBias()) {
    auto biasType = cast<ShapedType>(bias.getType());
    if (!biasType.getElementType().isF32() || !biasType.hasStaticShape() ||
        biasType.getNumElements() != channels)
      return emitOpError("requires an F32 bias of one value a channel");
  }
  return success();
}

LogicalResult GatedDeltaNetGgmlPackedOp::verify() {
  if (getOutputs().size() != 2 && getOutputs().size() != 6)
    return emitOpError("requires two outputs, the attention rows and the "
                       "state, or six with the step's inputs");
  if (failed(verifyDpsMode(*this)))
    return failure();
  for (Value output : getOutputs())
    if (!hasIdentityMemRefLayout(output))
      return emitOpError("requires identity-layout output memrefs");
  const int64_t hk = getHeadsQk(), hv = getHeadsV(), d = getHeadSize();
  if (hk <= 0 || hv <= 0 || hv % hk != 0 || (d != 64 && d != 128))
    return emitOpError("requires Hv a multiple of Hk and D 64 or 128");
  auto qkvType = cast<ShapedType>(getQkv().getType());
  auto alphaType = cast<ShapedType>(getAlpha().getType());
  auto betaType = cast<ShapedType>(getBeta().getType());
  auto stateType = cast<ShapedType>(getState().getType());
  auto outType = cast<ShapedType>(getOutputs()[0].getType());
  for (Value value : {getQkv(), getAlpha(), getBeta(), getDtBias(), getA(),
                      getState(), getOutputs()[0], getOutputs()[1]})
    if (!cast<ShapedType>(value.getType()).getElementType().isF32())
      return emitOpError("requires f32 operands");
  if (qkvType.getRank() != 4 || qkvType.isDynamicDim(3) ||
      qkvType.getDimSize(3) != (2 * hk + hv) * d || alphaType.getRank() != 4 ||
      betaType.getRank() != 4 || alphaType.getDimSize(3) != hv ||
      betaType.getDimSize(3) != hv)
    return emitOpError("requires packed [1, 1, T, (2 Hk + Hv) D] rows and "
                       "[1, 1, T, Hv] alpha and beta");
  if (!stateType.hasStaticShape() || stateType.getNumElements() != hv * d * d ||
      getOutputs()[1].getType() != getState().getType())
    return emitOpError("requires a state of Hv * D * D values, written back as "
                       "its type");
  if (outType.getRank() != 4 || outType.isDynamicDim(3) ||
      outType.getDimSize(3) != hv * d)
    return emitOpError("requires [.., Hv * D] attention rows");
  if (failed(verifyGatedDeltaNetReplay(*this, 1, hv, d, getReplay(), 1,
                                       getKeepReplayed())))
    return failure();
  if (getOutputs().size() == 6) {
    const auto rows = [&](Value value, int64_t heads, int64_t width) {
      auto type = cast<ShapedType>(value.getType());
      return type.getRank() == 4 && type.getElementType().isF32() &&
             type.getDimSize(0) == 1 &&
             areCompatibleDimensions(type.getDimSize(1),
                                     qkvType.getDimSize(2)) &&
             type.getDimSize(2) == heads && type.getDimSize(3) == width;
    };
    ValueRange outputs = getOutputs();
    if (!rows(outputs[2], hk, d) || !rows(outputs[3], hv, d) ||
        !rows(outputs[4], hv, 1) || !rows(outputs[5], hv, 1))
      return emitOpError("requires the step's keys [1, T, Hk, D], values "
                         "[1, T, Hv, D], gates and betas [1, T, Hv, 1]");
  }
  return success();
}

LogicalResult KQuantGetRowsOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto indicesType = cast<ShapedType>(getIndices().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!indicesType.getElementType().isInteger(32) ||
      !outputType.getElementType().isF32() || outputType.getRank() < 1)
    return emitOpError("requires i32 indices and an f32 output of rows");
  if (outputType.getShape().back() != getK())
    return emitOpError("requires the output's innermost dimension to be K");
  if (indicesType.hasStaticShape() && outputType.hasStaticShape() &&
      indicesType.getNumElements() * getK() != outputType.getNumElements())
    return emitOpError("requires a row of the output per index");
  return verifyPackedWeights(*this, cast<ShapedType>(getTable().getType()),
                             getN(), getK(), getFormat(), "table");
}

LogicalResult SsmScanOp::verify() {
  if (getOutputs().empty() || getOutputs().size() > 2)
    return emitOpError("requires the packed output, and optionally the final "
                       "states");
  if (failed(verifyDpsMode(*this)))
    return failure();
  for (Value output : getOutputs())
    if (!hasIdentityMemRefLayout(output))
      return emitOpError("requires identity-layout output memrefs");
  const std::array<ShapedType, 7> types = {
      cast<ShapedType>(getStates().getType()),
      cast<ShapedType>(getX().getType()),
      cast<ShapedType>(getDt().getType()),
      cast<ShapedType>(getA().getType()),
      cast<ShapedType>(getB().getType()),
      cast<ShapedType>(getC().getType()),
      cast<ShapedType>(getOutputs()[0].getType())};
  for (ShapedType type : types)
    if (type.getRank() != 4 || !type.getElementType().isF32())
      return emitOpError("requires rank-4 f32 data and output");
  auto idsType = cast<ShapedType>(getIds().getType());
  if (idsType.getRank() != 4 || !idsType.getElementType().isInteger(32))
    return emitOpError("requires rank-4 i32 ids");
  const auto &[statesType, xType, dtType, aType, bType, cType, outputType] =
      types;
  const int64_t heads = xType.getDimSize(2);
  const int64_t width = xType.getDimSize(3);
  const int64_t stateWidth = statesType.getDimSize(3);
  const int64_t groups = bType.getDimSize(2);
  if (ShapedType::isDynamic(heads) || ShapedType::isDynamic(width) ||
      ShapedType::isDynamic(stateWidth) || ShapedType::isDynamic(groups) ||
      groups <= 0 || heads % groups != 0)
    return emitOpError(
        "requires static heads, widths and groups, heads a multiple of groups");
  if (statesType.getDimSize(1) != heads || statesType.getDimSize(2) != width)
    return emitOpError("requires states [rows, H, D, S]");
  for (int64_t dimension = 0; dimension < 2; ++dimension)
    if (!areCompatibleDimensions(bType.getDimSize(dimension),
                                 xType.getDimSize(dimension)) ||
        !areCompatibleDimensions(dtType.getDimSize(dimension + 1),
                                 xType.getDimSize(dimension)))
      return emitOpError("requires the sequences and tokens of every operand "
                         "alike");
  if (bType.getShape() != cType.getShape() || bType.getDimSize(3) != stateWidth)
    return emitOpError("requires B and C [B, T, G, S]");
  if (dtType.getDimSize(0) != 1 || dtType.getDimSize(3) != heads ||
      aType.getDimSize(0) != 1 || aType.getDimSize(1) != 1 ||
      aType.getDimSize(2) != heads || aType.getDimSize(3) != 1)
    return emitOpError("requires dt [1, B, T, H] and one decay a head");
  if (idsType.getDimSize(0) != 1 || idsType.getDimSize(1) != 1 ||
      idsType.getDimSize(2) != 1 ||
      !areCompatibleDimensions(idsType.getDimSize(3), xType.getDimSize(0)))
    return emitOpError("requires one id a sequence");
  if (outputType.getDimSize(0) != 1 || outputType.getDimSize(1) != 1 ||
      outputType.getDimSize(2) != 1)
    return emitOpError("requires a packed output [1, 1, 1, N]");
  const int64_t sequences = xType.getDimSize(0);
  const int64_t tokens = xType.getDimSize(1);
  if (!ShapedType::isDynamic(sequences) && !ShapedType::isDynamic(tokens) &&
      !outputType.isDynamicDim(3) &&
      outputType.getDimSize(3) !=
          sequences * heads * width * (tokens + stateWidth))
    return emitOpError("requires a packed output of B*T*H*D + B*H*D*S values");
  if (getOutputs().size() == 2) {
    auto finalType = cast<ShapedType>(getOutputs()[1].getType());
    if (!finalType.getElementType().isF32() || !finalType.hasStaticShape() ||
        ShapedType::isDynamic(xType.getDimSize(0)) ||
        finalType.getNumElements() !=
            xType.getDimSize(0) * heads * width * stateWidth)
      return emitOpError("requires F32 final states of B * H * D * S values");
  }
  if (Value skip = getSkip()) {
    auto skipType = cast<ShapedType>(skip.getType());
    if (!skipType.getElementType().isF32() || !skipType.hasStaticShape() ||
        skipType.getNumElements() != heads)
      return emitOpError("requires an F32 skip of one value a head");
  }
  if (Value bias = getDtBias()) {
    auto biasType = cast<ShapedType>(bias.getType());
    if (!biasType.getElementType().isF32() || !biasType.hasStaticShape() ||
        biasType.getNumElements() != heads)
      return emitOpError("requires an F32 dt bias of one value a head");
  }
  return success();
}

/// The head knobs of hip.set_rows and hip.head_norm_rope against rows of
/// `width`: both angles or neither, `rope_heads` heads of an even rotation
/// within them, and a norm of an F32 head (the rotated one, when rotated).
static LogicalResult verifyHeadTransform(Operation *op, int64_t width,
                                         Value cos, Value sin, Value norm,
                                         int64_t ropeHeads, int64_t rotary) {
  if (static_cast<bool>(cos) != static_cast<bool>(sin))
    return op->emitOpError("requires both of cos and sin, or neither");
  int64_t headWidth = width;
  if (cos) {
    if (ropeHeads <= 0 || width % ropeHeads != 0 || rotary <= 0 ||
        rotary % 2 != 0 || rotary > width / ropeHeads)
      return op->emitOpError("requires rope_heads dividing the width and an "
                             "even rotary_dim within a head");
    headWidth = width / ropeHeads;
    for (Value angles : {cos, sin}) {
      auto type = cast<ShapedType>(angles.getType());
      if (!type.getElementType().isF32() || type.getRank() < 2 ||
          type.isDynamicDim(type.getRank() - 1) ||
          type.getShape().back() != rotary / 2)
        return op->emitOpError(
            "requires F32 cos and sin [.., T, rotary_dim / 2]");
    }
  }
  if (!norm)
    return success();
  auto normType = cast<ShapedType>(norm.getType());
  if (!normType.getElementType().isF32() || !normType.hasStaticShape() ||
      normType.getNumElements() <= 0 ||
      width % normType.getNumElements() != 0 ||
      (cos && normType.getNumElements() != headWidth))
    return op->emitOpError("requires an F32 norm of a head's width, the "
                           "rotated head's when rotated");
  return success();
}

LogicalResult SetRowsOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto rowsType = cast<ShapedType>(getRows().getType());
  auto indicesType = cast<ShapedType>(getIndices().getType());
  auto destinationType = cast<ShapedType>(getDestination().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  const Type stateType = outputType.getElementType();
  if (!rowsType.getElementType().isF32() || rowsType.getRank() != 2 ||
      outputType.getRank() != 2 || destinationType.getRank() != 2 ||
      !(stateType.isF16() || stateType.isF32()) ||
      destinationType.getElementType() != stateType ||
      failed(mlir::verifyCompatibleShape(destinationType.getShape(),
                                         outputType.getShape())))
    return emitOpError("requires F32 rows [T, W] written into an f16 or f32 "
                       "state [C, W] of the destination's type");
  if (rowsType.isDynamicDim(1) || outputType.isDynamicDim(1) ||
      rowsType.getDimSize(1) != outputType.getDimSize(1))
    return emitOpError("requires the rows' static width to be the state's");
  if (!(indicesType.getElementType().isInteger(32) ||
        indicesType.getElementType().isInteger(64)) ||
      indicesType.getRank() < 1 || indicesType.getRank() > 2 ||
      (indicesType.getRank() == 2 && indicesType.getDimSize(1) != 1) ||
      failed(mlir::verifyCompatibleShape(
          ArrayRef<int64_t>{indicesType.getDimSize(0)},
          ArrayRef<int64_t>{rowsType.getDimSize(0)})))
    return emitOpError("requires i32 or i64 indices [T] or [T, 1], one a row");
  return verifyHeadTransform(*this, rowsType.getDimSize(1), getCos(), getSin(),
                             getNorm(), getRopeHeads(), getRotaryDim());
}

LogicalResult HeadNormRopeOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto rowsType = cast<ShapedType>(getRows().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!rowsType.getElementType().isF32() ||
      !outputType.getElementType().isF32() || rowsType.getRank() != 2 ||
      rowsType.isDynamicDim(1) ||
      failed(mlir::verifyCompatibleShape(rowsType.getShape(),
                                         outputType.getShape())))
    return emitOpError("requires F32 rows [T, W] of a static width, and "
                       "output rows alike");
  if (!getCos() && !getNorm())
    return emitOpError("requires a norm or a rotation");
  return verifyHeadTransform(*this, rowsType.getDimSize(1), getCos(), getSin(),
                             getNorm(), getRopeHeads(), getRotaryDim());
}

LogicalResult MoeRouteOp::verify() {
  if (getOutputs().size() != 2)
    return emitOpError("requires two outputs: the weights and the expert ids");
  if (failed(verifyDpsMode(*this)))
    return failure();
  for (Value output : getOutputs())
    if (!hasIdentityMemRefLayout(output))
      return emitOpError("requires identity-layout output memrefs");
  auto logitsType = cast<ShapedType>(getLogits().getType());
  auto weightsType = cast<ShapedType>(getOutputs()[0].getType());
  auto idsType = cast<ShapedType>(getOutputs()[1].getType());
  if (!logitsType.getElementType().isF32() ||
      !weightsType.getElementType().isF32() ||
      !idsType.getElementType().isInteger(32))
    return emitOpError("requires f32 logits and weights and i32 expert ids");
  const int64_t rank = logitsType.getRank();
  if (rank < 1 || weightsType.getRank() != rank || idsType.getRank() != rank)
    return emitOpError("requires equal-rank logits and outputs");
  const int64_t experts = logitsType.getDimSize(rank - 1);
  const int64_t k = getK();
  if (ShapedType::isDynamic(experts) || experts <= 0 ||
      experts > HIP_MOE_ROUTE_MAX_EXPERTS)
    return emitOpError("requires a static count of at most ")
           << HIP_MOE_ROUTE_MAX_EXPERTS << " experts";
  if (k <= 0 || k > HIP_MOE_ROUTE_MAX_SELECTED || k > experts)
    return emitOpError("requires k in [1, min(")
           << HIP_MOE_ROUTE_MAX_SELECTED << ", experts)]";
  if (weightsType.getDimSize(rank - 1) != k ||
      idsType.getDimSize(rank - 1) != k)
    return emitOpError("requires k weights and expert ids per row");
  for (int64_t dimension : llvm::seq<int64_t>(rank - 1)) {
    const int64_t rows = logitsType.getDimSize(dimension);
    if (!areCompatibleDimensions(rows, weightsType.getDimSize(dimension)) ||
        !areCompatibleDimensions(rows, idsType.getDimSize(dimension)))
      return emitOpError("requires the outputs' rows to be the logits'");
  }
  if (getGate() != "softmax" && getGate() != "sigmoid" && getGate() != "none")
    return emitOpError("requires gate \"softmax\", \"sigmoid\" or \"none\"");
  if ((getGate() == "sigmoid") != static_cast<bool>(getBias()))
    return emitOpError("requires a bias exactly with gate \"sigmoid\"");
  if (Value bias = getBias()) {
    auto biasType = cast<ShapedType>(bias.getType());
    if (!biasType.getElementType().isF32() || !biasType.hasStaticShape() ||
        biasType.getNumElements() != experts)
      return emitOpError("requires an F32 bias of one value an expert");
  }
  const llvm::APFloat &floor = getDenominatorFloorAttr().getValue();
  if (!floor.isFinite() || floor.isNegative() ||
      !getScaleAttr().getValue().isFinite())
    return emitOpError(
        "requires a finite non-negative floor and a finite scale");
  if (getDelayedSoftmax() && (getGate() != "none" || !floor.isZero()))
    return emitOpError(
        "requires gate \"none\" and no floor for a softmax over the selection");
  return success();
}
LogicalResult StridedGatherOp::verify() {
  if (failed(verifyDpsMode(*this)))
    return failure();
  if (!hasIdentityMemRefLayout(getOutput()))
    return emitOpError("requires an identity-layout output memref");
  auto sourceType = cast<ShapedType>(getSource().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (outputType.getRank() != 4 || getStrides().size() != 4)
    return emitOpError("requires a rank-4 output and a stride for each of "
                       "its dimensions");
  if (sourceType.getElementType() != outputType.getElementType())
    return emitOpError("requires the source's element type");
  Type element = outputType.getElementType();
  const unsigned bits =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
    return emitOpError("requires elements of 1, 2, 4 or 8 bytes");
  return success();
}
