/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipGraphDialect.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::hip;

IntegerType mlir::hip::getHipStorageType(quant::QuantizedType type) {
  unsigned width = std::max(type.getStorageTypeIntegralWidth(), 8u);
  return IntegerType::get(type.getContext(), width,
                          type.isSigned() ? IntegerType::Signless
                                          : IntegerType::Unsigned);
}

bool mlir::hip::isQuantized(Type type) {
  return isa<quant::QuantizedType>(getElementTypeOrSelf(type));
}

bool mlir::hip::isLayoutDependentQuantType(Type type) {
  return isa<quant::UniformQuantizedPerAxisType,
             quant::UniformQuantizedSubChannelType>(getElementTypeOrSelf(type));
}

LogicalResult mlir::hip::verifyQuantTypeFitsShape(
    Type quantType, ShapedType shaped,
    function_ref<InFlightDiagnostic()> emitError) {
  if (auto perAxis = dyn_cast<quant::UniformQuantizedPerAxisType>(quantType)) {
    if (!shaped.hasRank())
      return success();
    int64_t axis = perAxis.getQuantizedDimension();
    if (axis >= shaped.getRank())
      return emitError() << "per-axis quantized dimension " << axis
                         << " is out of range for rank " << shaped.getRank();
    int64_t dim = shaped.getDimSize(axis);
    int64_t numScales = perAxis.getScales().size();
    if (!ShapedType::isDynamic(dim) && dim != numScales)
      return emitError() << "per-axis type has " << numScales
                         << " scales for dimension " << axis << " of size "
                         << dim;
    return success();
  }

  auto subChannel = dyn_cast<quant::UniformQuantizedSubChannelType>(quantType);
  if (!subChannel || !shaped.hasRank())
    return success();
  ArrayRef<int64_t> scaleShape = subChannel.getScales().getType().getShape();
  if (static_cast<int64_t>(scaleShape.size()) != shaped.getRank())
    return emitError() << "sub-channel scales have rank " << scaleShape.size()
                       << ", the tensor has rank " << shaped.getRank();
  // A dim that is not listed is one block spanning the whole dim. As in ONNX
  // (and unlike upstream's quant cast ops), the last block may be partial:
  // a dim of size d in blocks of b has ceil(d / b) scales.
  SmallVector<int64_t> blockSizes(shaped.getShape());
  for (auto [dim, blockSize] : subChannel.getBlockSizeInfo()) {
    if (dim >= shaped.getRank())
      return emitError() << "sub-channel quantized dimension " << dim
                         << " is out of range for rank " << shaped.getRank();
    blockSizes[dim] = blockSize;
  }
  for (auto [index, dim] : llvm::enumerate(shaped.getShape())) {
    if (ShapedType::isDynamic(dim))
      continue;
    int64_t blockSize = blockSizes[index];
    if (blockSize <= 0 || llvm::divideCeil(dim, blockSize) != scaleShape[index])
      return emitError() << "sub-channel scales of shape [" << scaleShape
                         << "] do not tile dimension " << index << " of size "
                         << dim << " in blocks of " << blockSize;
  }
  return success();
}

Type mlir::hip::toHipStorageType(Type type) {
  auto quantType = dyn_cast<quant::QuantizedType>(getElementTypeOrSelf(type));
  if (!quantType)
    return type;
  Type storage = getHipStorageType(quantType);
  if (auto shaped = dyn_cast<ShapedType>(type))
    return shaped.clone(storage);
  return storage;
}

bool mlir::hip::isQuantizedOp(Operation *op) {
  if (auto quantOp = dyn_cast<HipQuantCapableOpInterface>(op))
    return quantOp.isQuantized();
  auto quantized = [](Type type) { return isQuantized(type); };
  return llvm::any_of(op->getOperandTypes(), quantized) ||
         llvm::any_of(op->getResultTypes(), quantized);
}

SmallVector<Type> mlir::hip::getOperandQuantTypes(Operation *op) {
  if (auto quantOp = dyn_cast<HipQuantCapableOpInterface>(op))
    return quantOp.getOperandQuantTypes();
  SmallVector<Type> types;
  for (Value value : op->getOperands())
    if (isa<ShapedType>(value.getType()))
      types.push_back(getElementTypeOrSelf(value.getType()));
  for (Type type : op->getResultTypes())
    types.push_back(getElementTypeOrSelf(type));
  return types;
}

SmallVector<quant::UniformQuantizedType, 3>
mlir::hip::getQuantElementTypes(Operation *op) {
  auto quantOp = dyn_cast<HipQuantCapableOpInterface>(op);
  if (!quantOp)
    return {};
  SmallVector<quant::UniformQuantizedType, 3> result;
  for (Type type : quantOp.getOperandQuantTypes()) {
    auto quantType = dyn_cast<quant::UniformQuantizedType>(type);
    if (!quantType)
      return {};
    result.push_back(quantType);
  }
  return result;
}

LogicalResult mlir::hip::verifyQuantTypes(Operation *op, ValueRange operands) {
  // Operands may mix quantized and float types (e.g. a weight-only matmul).
  auto attr = op->getAttrOfType<ArrayAttr>("quant_types");
  auto emitError = [op] { return op->emitOpError(); };
  if (!attr) {
    for (Value value : operands)
      if (auto shaped = dyn_cast<ShapedType>(value.getType()))
        if (failed(verifyQuantTypeFitsShape(shaped.getElementType(), shaped,
                                            emitError)))
          return failure();
    return success();
  }

  if (llvm::any_of(operands,
                   [](Value value) { return isQuantized(value.getType()); }))
    return op->emitOpError(
        "'quant_types' is only valid on storage-typed operands");
  if (attr.size() != operands.size())
    return op->emitOpError("'quant_types' expects ")
           << operands.size() << " entries, got " << attr.size();

  for (auto [value, typeAttr] :
       llvm::zip_equal(operands, attr.getAsRange<TypeAttr>())) {
    Type operandType = getElementTypeOrSelf(value.getType());
    Type entry = typeAttr.getValue();
    // A non-quantized entry is the operand's own element type.
    if (auto quantType = dyn_cast<quant::QuantizedType>(entry))
      entry = getHipStorageType(quantType);
    if (operandType != entry)
      return op->emitOpError("operand element type ")
             << operandType << " does not match the 'quant_types' entry "
             << typeAttr.getValue();
    if (auto shaped = dyn_cast<ShapedType>(value.getType()))
      if (failed(
              verifyQuantTypeFitsShape(typeAttr.getValue(), shaped, emitError)))
        return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// HipQuantCapableOpInterface
//===----------------------------------------------------------------------===//

namespace mlir::hip {
#include "hip/Dialect/Hip/IR/HipQuantCapableOpInterface.cpp.inc"
} // namespace mlir::hip

SmallVector<Value> mlir::hip::getDefaultQuantOperands(Operation *op) {
  SmallVector<Value> operands;
  auto shaped = [](Value value) { return isa<ShapedType>(value.getType()); };
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
    llvm::append_range(operands,
                       llvm::make_filter_range(dps.getDpsInputs(), shaped));
    llvm::append_range(operands, dps.getDpsInits());
    return operands;
  }
  llvm::append_range(operands,
                     llvm::make_filter_range(op->getOperands(), shaped));
  llvm::append_range(operands, op->getResults());
  return operands;
}

SmallVector<Type>
mlir::hip::getDefaultOperandQuantTypes(Operation *op,
                                       ValueRange quantOperands) {
  if (auto attr = op->getAttrOfType<ArrayAttr>("quant_types"))
    return llvm::map_to_vector(attr.getAsRange<TypeAttr>(),
                               [](TypeAttr type) { return type.getValue(); });
  return llvm::map_to_vector(quantOperands, [](Value value) {
    return getElementTypeOrSelf(value.getType());
  });
}

namespace {

/// The interface's defaults for ops that do not declare it.
struct GenericQuantCapableModel
    : HipQuantCapableOpInterface::FallbackModel<GenericQuantCapableModel> {
  SmallVector<Value> getQuantOperands(Operation *op) const {
    return getDefaultQuantOperands(op);
  }
  SmallVector<Type> getOperandQuantTypes(Operation *op) const {
    return getDefaultOperandQuantTypes(op, getQuantOperands(op));
  }
  bool isQuantized(Operation *op) const {
    return llvm::any_of(getOperandQuantTypes(op),
                        [](Type type) { return hip::isQuantized(type); });
  }
  Type getInputQuantType(Operation *op, unsigned index) const {
    SmallVector<Type> types = getOperandQuantTypes(op);
    assert(index + 1 < types.size() && "not an input");
    return types[index];
  }
  Type getResultQuantType(Operation *op) const {
    return getOperandQuantTypes(op).back();
  }
  quant::UniformQuantizedType getUniformQuantType(Operation *op,
                                                  unsigned index) const {
    return dyn_cast<quant::UniformQuantizedType>(
        getOperandQuantTypes(op)[index]);
  }
};

// DPS ops that must not take quant types.
constexpr llvm::StringLiteral kNotQuantCapable[] = {
    // Q/DQ and ops that are already quantized.
    "hip.quantize_linear", "hip.dequantize_linear", "hip.qadd", "hip.qmul",
    "hip.qmatmul", "hip.qgemm", "hip.qconv", "hip.qsigmoid",
    "hip.qlpnormalization", "hip.qlinear_conv", "hip.qlinear_matmul",
    "hip.quant_conv", "hip.quant_matmul", "hip.matmul_nbits",
    "hip.matmul_nbits_group", "hip.matmul_packed", "hip.qmoe", "hip.qmoe_amd",
    "hip.dequant_bnb4", "hip.unpack_int4", "hip.gather_block_quantized",
    "hip.kquant_get_rows", "hip.kquant_matmul", "hip.kquant_matmul_q8_1",
    "hip.kquant_swiglu_q8_1", "hip.quantize_q8_1", "hip.skip_rms_norm_q8_1",
    // Still reach a kernel through QMulFusion / QSigmoidFusion.
    "hip.mul", "hip.sigmoid",
    // Layout: run on storage ints (QdqRoundTrip), no requantization.
    "hip.transpose", "hip.expand", "hip.slice", "hip.pad", "hip.tile",
    // Element type conversion and graph containers.
    "hip.cast", "hip.rocmlir"};

} // namespace

void mlir::hip::attachQuantCapableInterface(Dialect *dialect) {
  MLIRContext *ctx = dialect->getContext();
  // A stale name would silently stop excluding its op.
  assert(llvm::all_of(kNotQuantCapable,
                      [&](StringRef name) {
                        return RegisteredOperationName::lookup(name, ctx);
                      }) &&
         "unknown op in kNotQuantCapable");
  for (RegisteredOperationName name :
       ctx->getRegisteredOperationsByDialect(dialect->getNamespace())) {
    if (!name.hasInterface<DestinationStyleOpInterface>() ||
        name.hasInterface<HipQuantCapableOpInterface>() ||
        llvm::is_contained(kNotQuantCapable, name.getStringRef()))
      continue;
    name.attachInterface<GenericQuantCapableModel>();
  }
}

//===----------------------------------------------------------------------===//
// StorageCastOp
//===----------------------------------------------------------------------===//

LogicalResult StorageCastOp::verify() {
  auto inType = cast<RankedTensorType>(getInput().getType());
  auto outType = cast<RankedTensorType>(getResult().getType());
  if (inType.getShape() != outType.getShape())
    return emitOpError("input and result shapes must match");

  auto inQuant = dyn_cast<quant::QuantizedType>(inType.getElementType());
  auto outQuant = dyn_cast<quant::QuantizedType>(outType.getElementType());
  if (static_cast<bool>(inQuant) == static_cast<bool>(outQuant))
    return emitOpError("exactly one side must be quantized");

  quant::QuantizedType quantType = inQuant ? inQuant : outQuant;
  Type storage = inQuant ? outType.getElementType() : inType.getElementType();
  if (storage != getHipStorageType(quantType))
    return emitOpError("storage type ")
           << storage << " does not match " << quantType << " (expected "
           << getHipStorageType(quantType) << ")";
  return verifyQuantTypeFitsShape(quantType, inType,
                                  [this] { return emitOpError(); });
}

OpFoldResult StorageCastOp::fold(FoldAdaptor) {
  // cast(cast(x)) -> x when it restores x's type.
  if (auto producer = getInput().getDefiningOp<StorageCastOp>())
    if (producer.getInput().getType() == getType())
      return producer.getInput();
  return {};
}
