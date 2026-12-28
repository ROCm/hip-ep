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
#include "llvm/ADT/ArrayRef.h"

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
/// Memory-address carriers are resolved only when `allowMemorySource` is set.
/// That address is process-local and valid only while the producer that
/// recorded it is live, which a pass cannot establish on its own; textual pass
/// invocation would dereference it blind. Only an in-process caller that owns
/// the importer's storage (the production EP compile, which injects a
/// FileSystem) may set it.
///
/// External i1 bytes (one byte per element) are normalized to one-bit values.
///
/// Fails (without diagnostics) when the payload does not match `type` or the
/// source cannot be read.
FailureOr<DenseElementsAttr> readConstantData(ConstantOp constant,
                                              RankedTensorType type,
                                              bool allowMemorySource = false);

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

/// The value of a scalar factor (getScalarFactor) as the graph computes it:
/// the constant, or, for each hip.reciprocal on the way, the reciprocal of
/// the value below it, rounded to the type of the constant. Returns nullopt
/// for a value that is no scalar factor and for the reciprocal of zero.
/// `*outOfRange`, when given, tells whether a reciprocal overflowed or
/// underflowed in that type (to an infinity, or to a subnormal number that
/// lost bits): the graph then multiplies by a value that is far from the
/// reciprocal.
std::optional<llvm::APFloat> getScalarFactorValue(Value value,
                                                  bool *outOfRange = nullptr);

/// Whether a multiplication by the scalar factor `scalar`, or a division by
/// it with `divides`, does not enlarge its operand: the factor as the graph
/// computes it (getScalarFactorValue) has a magnitude of at most 1, a divisor
/// one of at least 1. False for a value that is no scalar factor.
bool scalarScaleShrinks(Value scalar, bool divides);

/// Whether a chain of scalar scales, `factors` in the order the graph
/// applies them, keeps a value in range at every step whenever the value
/// before the chain and the value after it are in range: the product of the
/// factors up to each step lies, in magnitude, between 1 and the product of
/// all of them, which is finite and not zero. The graph rounds after every
/// step, so "times 2^-100, times 2^-100, times 2^100, times 2^100"
/// underflows to zero in the middle where the one factor 1 keeps the value,
/// and "times 4, times 1/8" can overflow there. One factor always passes.
/// This is the rule for every place that applies such a chain as one factor:
/// the scale of an attention kernel and a scale folded into weights.
bool scaleChainStaysInRange(llvm::ArrayRef<double> factors);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_IR_HIP_CONSTANT_DATA_H
