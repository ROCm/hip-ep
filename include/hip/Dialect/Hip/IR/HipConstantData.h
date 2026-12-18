/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_IR_HIP_CONSTANT_DATA_H
#define HIP_DIALECT_IR_HIP_CONSTANT_DATA_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"

#include <optional>

namespace mlir {
namespace hip {

/// Read the payload of a `hip.constant` carrier as a `DenseElementsAttr` of
/// `type`, whatever source it holds.
///
/// "Compile-time constant" is not the same as "inline `value`": the importer
/// externalizes initializers past a small byte threshold, so an ordinary weight
/// reaches the compiler as a file-backed byte range or a memory-address range
/// rather than an inline attribute.
///
/// Memory-address carriers are never resolved. That address is process-local
/// and valid only while the producer that recorded it is live, which a pass
/// cannot establish; textual pass invocation would dereference it blind.
///
/// Fails (without diagnostics) when the payload does not match `type` or the
/// source cannot be read.
FailureOr<DenseElementsAttr> readConstantData(ConstantOp constant,
                                              RankedTensorType type);

/// The OHWI (KYXC) copy of the OIHW (KCYX) conv weights `constant` carries,
/// element bits preserved, read through readConstantData. A memory-address
/// carrier is read only when `memorySources` says its address is live (the EP
/// compiling ORT initializers in place, as for hip-externalize-constants).
/// Fails on a dynamic or non-rank-4 type and on an element type that is not a
/// whole number of bytes.
FailureOr<DenseElementsAttr> transposeOihwToOhwi(ConstantOp constant,
                                                 RankedTensorType oihw,
                                                 bool memorySources);

/// The factor of a scale by a scalar constant. An imported division by a
/// constant arrives as a multiplication by the hip.reciprocal of the constant;
/// `divide` then says that `value` is the divisor, so that a caller can divide
/// by it rather than multiply by a rounded reciprocal.
struct ScalarFactor {
  llvm::APFloat value;
  bool divide;
};

/// `value` as a scalar factor: a one-element inline float constant (a
/// multiplication by it), or the hip.reciprocal of a scalar factor (a
/// division by it). Returns nullopt for any other value.
std::optional<ScalarFactor> getScalarFactor(Value value);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_IR_HIP_CONSTANT_DATA_H
