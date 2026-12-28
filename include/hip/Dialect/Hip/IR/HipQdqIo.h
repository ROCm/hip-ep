/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HipQdqIo.h - Quantized I/O of a float kernel -------------*- C++ -*-===//
//
// The four `qdq_*` attributes an op declares with Hip_QdqIoAttrs (HipOps.td):
// with them the op reads and writes quantized codes and its kernel does the
// dequantize and the quantize. Shared by the fusion that creates the form,
// the verifiers of the ops that take it and their lowerings.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_IR_HIPQDQIO_H
#define HIP_DIALECT_HIP_IR_HIPQDQIO_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <optional>

namespace mlir {
namespace hip {

/// The quantization parameters of the two ends.
struct QdqIo {
  float inputScale;
  int64_t inputZeroPoint;
  float outputScale;
  int64_t outputZeroPoint;
};

inline constexpr const char *kQdqInputScaleAttr = "qdq_input_scale";
inline constexpr const char *kQdqInputZeroPointAttr = "qdq_input_zp";
inline constexpr const char *kQdqOutputScaleAttr = "qdq_output_scale";
inline constexpr const char *kQdqOutputZeroPointAttr = "qdq_output_zp";

/// The parameters of a second quantized data input (Hip_QdqSecondInputAttrs),
/// which is dequantized with its own scale and zero point.
struct QdqSecondInput {
  float scale;
  int64_t zeroPoint;
};

inline constexpr const char *kQdqInput2ScaleAttr = "qdq_input2_scale";
inline constexpr const char *kQdqInput2ZeroPointAttr = "qdq_input2_zp";

/// Whether `elementType` is a storage type of the quantized form: an 8- or
/// 16-bit integer.
bool isQdqIoStorageType(Type elementType);

/// The parameters of `op`, or nullopt when it is the float op. An op that
/// carries only some of the attributes does not verify, so one attribute
/// decides.
std::optional<QdqIo> getQdqIo(Operation *op);

/// Sets the four attributes on `op`.
void setQdqIo(Operation *op, const QdqIo &io);

/// The parameters of the second quantized input of `op`, or nullopt.
std::optional<QdqSecondInput> getQdqSecondInput(Operation *op);

/// Sets the two attributes of the second quantized input on `op`.
void setQdqSecondInput(Operation *op, const QdqSecondInput &input);

/// The rules of the form for `op`, whose quantized data operand is `input`
/// and whose quantized result buffer is `output`: all four attributes or
/// none; with them, both ends one 8- or 16-bit integer type, finite positive
/// scales and zero points inside the range of the type. Without the
/// attributes nothing is checked.
LogicalResult verifyQdqIo(Operation *op, Value input, Value output);

/// The rules of a second quantized input `input2` of `op`, on top of
/// verifyQdqIo: its two attributes are present exactly when the four are,
/// and it has the storage type of `input`.
LogicalResult verifyQdqSecondInput(Operation *op, Value input, Value input2);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_HIP_IR_HIPQDQIO_H
